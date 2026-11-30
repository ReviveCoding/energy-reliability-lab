"""Common-contract cross-fitted whole-tree selection with full-label refitting."""
from __future__ import annotations
import numpy as np
from common import offline3,load_module,LAB,packaged
v5=load_module('offline_v5_readonly_v6',LAB/'v5/market_signal/offline.py')
old4=v5.old4
truth_tables,project_joint=v5.truth_tables,v5.project_joint
mix_trees,diagnose=v5.mix_trees,v5.diagnose


def choose_oof_weight(fold_trees,data,fold_validation):
    options=[]
    for w in old4.weights_grid():
        numerator=0.;denom=0
        for trees,ix in zip(fold_trees,fold_validation):
            numerator+=len(ix)*offline3.score_tree(mix_trees(trees,w),data,ix)['log_score'];denom+=len(ix)
        options.append((numerator/denom,tuple(w)))
    value,weight=min(options)
    return np.asarray(weight),dict(oof_loss=value,weights=weight,candidates=len(options),oof_labels=denom)


def run_offline(cfg,seeds,offset):
    rows=[];details=[];costs=[];ix=old4.reserve_indices(cfg);selection=ix['select'];cut=len(selection)//2
    build,mix=selection[:cut],selection[cut:];validation=[selection[::2],selection[1::2]]
    for dgp in ('independent','dependent','null'):
      for seed in seeds:
        data=offline3.generate_data(offset+seed,cfg,dgp);gen,disc,contracts,fitlog=old4.fit_sources(data,cfg,ix,'common')
        for source,contract in contracts.items():
            cache={}
            def obtain(w):
                key=tuple(w)
                if key not in cache:cache[key]=old4.build_tree(gen,disc,contract,w,cfg)[0]
                return cache[key]
            def global_choice(index):return min(old4.weights_grid(),key=lambda w:offline3.score_tree(obtain(w),data,index)['log_score'])
            def fit_bundle(index):
                weight=global_choice(index);glob=obtain(weight)
                hist,diag=old4.build_tree(gen,disc,contract,weight,cfg,tuple(v[index] for v in data))
                return [independent,glob,hist],diag
            independent=obtain(np.array([1.,0.,0.]));alltrees,alldiag=fit_bundle(selection);halftrees,halfdiag=fit_bundle(build)
            split_tree,split_choice=v5.choose_mixture(halftrees,data,mix)
            fold_trees=[];fold_logs=[]
            for val in validation:
                train=np.setdiff1d(selection,val,assume_unique=True)
                if np.intersect1d(train,val).size:raise AssertionError('OOF label overlap')
                trees,diag=fit_bundle(train);fold_trees.append(trees)
                fold_logs.append(dict(train_indices=train.tolist(),validation_indices=val.tolist(),label_overlap=0))
            weight,oof=choose_oof_weight(fold_trees,data,validation)
            full_refit=mix_trees(alltrees,weight)
            fold_mixtures=[mix_trees(trees,weight) for trees in fold_trees]
            fold_ensemble=mix_trees(fold_mixtures,[.5,.5])
            methods={'independence':independent,'global_all':alltrees[1],'history_all':alltrees[2],
                'history_half':halftrees[2],'split_whole_tree':split_tree,
                'oof_whole_tree_refit':full_refit,'oof_whole_tree_ensemble':fold_ensemble}
            for method,tree in methods.items():
                score=offline3.score_tree(tree,data,ix['test']);diag=diagnose(tree)
                if max(diag['max_coherence_error'],diag['root_leaf_error'])>3e-9:raise AssertionError('Common contract failed')
                is_oof=method.startswith('oof');is_mix=is_oof or method=='split_whole_tree'
                selected=weight if is_oof else np.asarray(split_choice['weights']) if is_mix else None
                rows.append(dict(dgp=dgp,contract_source=source,seed=seed,method=method,final_log_loss=score['log_score'],
                    final_brier=score['brier'],event_gain=score['prior_log_score']-score['log_score'],**diag,
                    unique_selection_labels=len(selection) if method not in ('independence','history_half') else 0 if method=='independence' else len(build),
                    deployed_history_labels=len(selection) if method in ('history_all','oof_whole_tree_refit') else len(build) if method in ('history_half','split_whole_tree','oof_whole_tree_ensemble') else 0,
                    meta_selection_labels=len(selection) if is_oof else len(mix) if method=='split_whole_tree' else 0,
                    oof_folds=2 if is_oof else 0,history_fits=3 if method=='oof_whole_tree_refit' else 2 if is_oof else 1 if method in ('history_all','history_half','split_whole_tree') else 0,
                    independence_weight=float(selected[0]) if selected is not None else None,
                    global_weight=float(selected[1]) if selected is not None else None,history_weight=float(selected[2]) if selected is not None else None,
                    historical_labels=fitlog['total_historical_labels'],test_labels_for_selection=0,issued_tree_mutations=0))
            details.append(dict(dgp=dgp,seed=seed,contract_source=source,fit=fitlog,split_selection=split_choice,oof=oof,
                fold_assignment=fold_logs,common_contract_fixed_before_any_meta_labels=True,
                oof_refit_is_not_an_independent_validation_certificate=True))
            costs.append(dict(dgp=dgp,seed=seed,contract_source=source,unique_selection_labels=len(selection),
                executed_history_fits=4,leaf_candidate_evaluations=4*cfg['contexts']*cfg['release_events']*15,
                split_meta_grid=15,oof_meta_grid=15,oof_meta_evaluations=30))
        print(f'offline v6 {dgp} seed={seed} done',flush=True)
    return packaged(rows,['dgp','contract_source'],['independence','global_all','history_all','split_whole_tree','oof_whole_tree_ensemble'],
        ['final_log_loss','final_brier','event_gain'],decisions=details,costs=costs)
