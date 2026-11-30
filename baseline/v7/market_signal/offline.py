"""A controlled refit-regularization comparison, preserving full-label history."""
from __future__ import annotations
import hashlib
import numpy as np
from common import LAB,load_module,offline3,packaged

old6=load_module('offline_v6_readonly_v7',LAB/'v6/market_signal/offline.py')
old4=old6.old4;truth_tables=old6.truth_tables;project_joint=old6.project_joint;mix_trees=old6.mix_trees;diagnose=old6.diagnose
choose_oof_weight=old6.choose_oof_weight


def tree_hash(tree):
    h=hashlib.sha256()
    for name in sorted(tree):h.update(np.ascontiguousarray(tree[name]).tobytes())
    return h.hexdigest()


def run_offline(cfg,seeds,offset):
    rows=[];details=[];costs=[];diagnostics=[];ix=old4.reserve_indices(cfg);selection=ix['select'];cut=len(selection)//2
    build,mix=selection[:cut],selection[cut:];validation=[selection[::2],selection[1::2]]
    for dgp in ('independent','dependent','null'):
      for seed in seeds:
        data=offline3.generate_data(offset+seed,cfg,dgp);gen,disc,contracts,fitlog=old4.fit_sources(data,cfg,ix,'common')
        for source in cfg['contract_sources']:
            contract=contracts[source];cache={}
            def obtain(w):
                key=tuple(w)
                if key not in cache:cache[key]=old4.build_tree(gen,disc,contract,w,cfg)[0]
                return cache[key]
            def global_choice(index):return min(old4.weights_grid(),key=lambda w:offline3.score_tree(obtain(w),data,index)['log_score'])
            def fit_bundle(index,prior_count=None):
                weight=global_choice(index);glob=obtain(weight);local_cfg=dict(cfg)
                if prior_count is not None:local_cfg['history_prior_count']=prior_count
                hist,diag=old4.build_tree(gen,disc,contract,weight,local_cfg,tuple(v[index] for v in data))
                return [independent,glob,hist],diag,weight
            independent=obtain(np.array([1.,0.,0.]));alltrees,alldiag,fullcenter=fit_bundle(selection)
            halftrees,halfdiag,halfcenter=fit_bundle(build);split_tree,split_choice=old6.v5.choose_mixture(halftrees,data,mix)
            fold_trees=[];fold_logs=[]
            for val in validation:
                train=np.setdiff1d(selection,val,assume_unique=True)
                if np.intersect1d(train,val).size:raise AssertionError('OOF label overlap')
                trees,diag,center=fit_bundle(train);fold_trees.append(trees)
                fold_logs.append(dict(train_indices=train.tolist(),validation_indices=val.tolist(),label_overlap=0,global_center=center.tolist()))
            weight,oof=choose_oof_weight(fold_trees,data,validation)
            # The multiplier is fixed by train-size ratio, not test performance.
            scaled_count=cfg['history_prior_count']*len(selection)/len(validation[0])
            scaled_cfg={**cfg,'history_prior_count':scaled_count}
            scaled_history,scaled_diag=old4.build_tree(gen,disc,contract,fullcenter,scaled_cfg,tuple(v[selection] for v in data))
            scaledtrees=[alltrees[0],alltrees[1],scaled_history]
            refit=mix_trees(alltrees,weight);scaled_refit=mix_trees(scaledtrees,weight)
            fold_mixtures=[mix_trees(trees,weight) for trees in fold_trees];ensemble=mix_trees(fold_mixtures,[.5,.5])
            methods={'independence':independent,'global_all':alltrees[1],'history_all':alltrees[2],
                'history_all_scaled':scaled_history,'history_half':halftrees[2],'split_whole_tree':split_tree,
                'oof_whole_tree_refit':refit,'oof_whole_tree_refit_scaled':scaled_refit,'oof_whole_tree_ensemble':ensemble}
            before={name:tree_hash(tree) for name,tree in methods.items()}
            for method,tree in methods.items():
                score=offline3.score_tree(tree,data,ix['test']);diag=diagnose(tree)
                if max(diag['max_coherence_error'],diag['root_leaf_error'])>3e-9:raise AssertionError('Common contract failed')
                is_oof=method.startswith('oof');is_mix=is_oof or method=='split_whole_tree'
                selected=weight if is_oof else np.asarray(split_choice['weights']) if is_mix else None
                prior=scaled_count if method.endswith('_scaled') else cfg['history_prior_count']
                rows.append(dict(dgp=dgp,contract_source=source,seed=seed,method=method,final_log_loss=score['log_score'],
                    final_brier=score['brier'],event_gain=score['prior_log_score']-score['log_score'],**diag,
                    unique_selection_labels=len(selection) if method not in ('independence','history_half') else 0 if method=='independence' else len(build),
                    deployed_history_labels=len(selection) if method in ('history_all','history_all_scaled','oof_whole_tree_refit','oof_whole_tree_refit_scaled') else len(build) if method in ('history_half','split_whole_tree','oof_whole_tree_ensemble') else 0,
                    meta_selection_labels=len(selection) if is_oof else len(mix) if method=='split_whole_tree' else 0,
                    history_prior_count=prior,oof_folds=2 if is_oof else 0,
                    independence_weight=float(selected[0]) if selected is not None else None,
                    global_weight=float(selected[1]) if selected is not None else None,history_weight=float(selected[2]) if selected is not None else None,
                    historical_labels=fitlog['total_historical_labels'],test_labels_for_selection=0,issued_tree_mutations=0,forecast_sha256=before[method]))
            # Every weight is examined on test only as an evaluator diagnostic. None is
            # selected here. Equal-data fold mean versus ensemble isolates Jensen's gap.
            for wi,w in enumerate(old4.weights_grid()):
                ftrees=[mix_trees(t,w) for t in fold_trees];average=mix_trees(ftrees,[.5,.5])
                mean_fold=float(np.mean([offline3.score_tree(t,data,ix['test'])['log_score'] for t in ftrees]))
                ensemble_loss=offline3.score_tree(average,data,ix['test'])['log_score']
                oofloss=float(np.mean([offline3.score_tree(t,data,val)['log_score'] for t,val in zip(ftrees,validation)]))
                jensen=mean_fold-ensemble_loss
                if jensen< -1e-12:raise AssertionError('Log-loss mixture Jensen inequality violated')
                diagnostics.append(dict(dgp=dgp,contract_source=source,seed=seed,weight_index=wi,independence_weight=float(w[0]),
                    global_weight=float(w[1]),history_weight=float(w[2]),oof_log_loss=oofloss,
                    test_average_fold_log_loss=mean_fold,test_ensemble_log_loss=ensemble_loss,test_jensen_gap=jensen,
                    test_refit64_log_loss=offline3.score_tree(mix_trees(alltrees,w),data,ix['test'])['log_score'],
                    test_refit_scaled_log_loss=offline3.score_tree(mix_trees(scaledtrees,w),data,ix['test'])['log_score'],
                    selected_by_oof=bool(np.array_equal(w,weight)),evaluation_only=True,test_selected_weight=False))
            if before!={name:tree_hash(tree) for name,tree in methods.items()}:raise AssertionError('Diagnostic changed issued tree')
            details.append(dict(dgp=dgp,seed=seed,contract_source=source,fit=fitlog,split_selection=split_choice,oof=oof,
                fold_assignment=fold_logs,full_global_center=fullcenter.tolist(),refit_history_prior_count=cfg['history_prior_count'],
                scaled_refit_history_prior_count=scaled_count,scale_rule='full_size/fold_training_size',
                common_contract_fixed_before_meta_labels=True,meta_weight_identical_across_refits=True,
                refit_not_independent_validation_certificate=True,test_diagnostics_did_not_change_decisions=True))
            costs.append(dict(dgp=dgp,seed=seed,contract_source=source,unique_selection_labels=len(selection),
                executed_history_fits=5,split_meta_grid=15,oof_meta_grid=15,oof_meta_evaluations=30,
                diagnostic_test_weight_count=15,diagnostic_test_labels_used_for_selection=0))
        print(f'offline v7 {dgp} seed={seed} done',flush=True)
    return packaged(rows,['dgp','contract_source'],['independence','history_all','split_whole_tree','oof_whole_tree_refit','oof_whole_tree_ensemble'],
        ['final_log_loss','final_brier','event_gain'],decisions=details,costs=costs,diagnostics=diagnostics)
