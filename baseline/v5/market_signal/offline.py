"""Whole-tree mixtures selected on a separate, chronologically later block."""
from __future__ import annotations
import numpy as np
from common import offline3,load_module,LAB,normalize,packaged
old4=load_module('offline_v4_readonly_v5',LAB/'v4/market_signal/offline.py')
truth_tables,project_joint=offline3.truth_tables,offline3.project_joint
weights_grid=old4.weights_grid


def joint_from_tree(tree):
    return tree['rho1'][:,:,None,None]*tree['rho2'][:,:,:,None]*tree['q2']


def diagnose(tree):
    p,r1,r2,q1,q2=[tree[k] for k in ('p0','rho1','rho2','q1','q2')]
    a=np.einsum('ge,geb->gb',r1,q1)-p;b=np.einsum('gej,gejb->geb',r2,q2)-q1
    c=np.einsum('ge,gej,gejb->gb',r1,r2,q2)-p
    rfirst=.5*abs(q1-p[:,None]).sum(-1);rsecond=.5*abs(q2-q1[:,:,None]).sum(-1)
    return dict(max_coherence_error=float(max(abs(a).max(),abs(b).max())),root_leaf_error=float(abs(c).max()),
        minimum_probability=float(min(tree[k].min() for k in ('p0','rho1','rho2','q1','q2'))),
        max_event_response_tv=float(max(rfirst.max(),rsecond.max())),
        mean_event_response_tv=float((np.einsum('ge,ge->g',r1,rfirst).mean()+np.einsum('ge,gej,gej->g',r1,r2,rsecond).mean())/2))


def mix_trees(trees,weights):
    w=np.asarray(weights,float)
    if len(w)!=len(trees) or np.any(w<0) or not np.isclose(w.sum(),1):raise ValueError('Simplex weights required')
    for tree in trees[1:]:
        for key in ('p0','rho1','rho2'):
            if not np.allclose(tree[key],trees[0][key],rtol=0,atol=2e-9):raise ValueError('Common contract required')
    joint=sum(a*joint_from_tree(t) for a,t in zip(w,trees))
    return offline3.tree_from_joint(joint)


def history_final(gen,disc,contract,center,cfg,selection_data):
    """Enumerate each parent; optimize children; rank by final loss plus KL penalties.

    Finite grid and parameter count match stagewise history. Evaluation count is
    larger and recorded. No test labels enter this optimization.
    """
    G,E,_,B=gen.shape;grid=weights_grid();gs,ys,es1,es2=selection_data
    counts=np.zeros((G,E,E,B));np.add.at(counts,(gs,es1,es2,ys),1)
    p0,rho1,rho2=[contract[k].copy() for k in ('p0','rho1','rho2')]
    q1=np.empty((G,E,B));q2=np.empty((G,E,E,B));choices=[];evaluations=0;strength=cfg['history_prior_count']
    for g in range(G):
        parent_parts,_=old4.joint_components(gen[g].sum(1),disc[g].sum(1),p0[g],rho1[g],cfg['projection_tolerance'])
        parent_ref=old4.mix_components(parent_parts,center);best=None
        for w in grid:
            J=old4.mix_components(parent_parts,w);parent=normalize(J)
            objective=strength*float(np.sum(parent_ref*np.log(parent_ref/J)));children=[];ws=[]
            for e in range(E):
                parts,_=old4.joint_components(gen[g,e],disc[g,e],parent[e],rho2[g,e],cfg['projection_tolerance'])
                reference=old4.mix_components(parts,center);options=[]
                for wc in grid:
                    leaf=old4.mix_components(parts,wc);conditional=normalize(leaf)
                    loss=-float(np.sum(counts[g,e]*np.log(conditional)))
                    penalty=strength*float(np.sum(reference*np.log(reference/leaf)))
                    options.append((loss+penalty,tuple(wc),conditional));evaluations+=1
                chosen=min(options,key=lambda x:(x[0],x[1]));objective+=chosen[0];children.append(chosen[2]);ws.append(chosen[1])
            item=(objective,tuple(w),parent,np.asarray(children),ws)
            if best is None or (item[0],item[1])<(best[0],best[1]):best=item
        q1[g]=best[2];q2[g]=best[3];choices.append(dict(context=g,parent_weights=best[1],child_weights=best[4],objective=best[0]))
    return dict(p0=p0,rho1=rho1,rho2=rho2,q1=q1,q2=q2),dict(choices=choices,leaf_candidate_evaluations=evaluations,parent_candidate_evaluations=G*len(grid))


def choose_mixture(trees,data,ix):
    options=[]
    for w in weights_grid():
        tree=mix_trees(trees,w);score=offline3.score_tree(tree,data,ix)['log_score'];options.append((score,tuple(w),tree))
    score,w,tree=min(options,key=lambda x:(x[0],x[1]))
    return tree,dict(weights=w,selection_log_loss=score,candidates=len(options))


def run_offline(cfg,seeds,offset):
    rows=[];details=[];ix=old4.reserve_indices(cfg);cut=int(len(ix['select'])*cfg['history_fit_fraction']);build_ix=ix['select'][:cut];mix_ix=ix['select'][cut:]
    assert build_ix.max()<mix_ix.min()<ix['test'].min()
    for dgp in ('independent','dependent','null'):
      for seed in seeds:
        data=offline3.generate_data(offset+seed,cfg,dgp);gen,disc,contracts,fitlog=old4.fit_sources(data,cfg,ix,'common')
        for source,contract in contracts.items():
            cache={}
            def obtain(w):
                k=tuple(w)
                if k not in cache:cache[k]=old4.build_tree(gen,disc,contract,w,cfg)[0]
                return cache[k]
            def best(ixx):return min(weights_grid(),key=lambda w:offline3.score_tree(obtain(w),data,ixx)['log_score'])
            wall=best(ix['select']);whalf=best(build_ix)
            independent=obtain(np.array([1.,0.,0.]));global_all=obtain(wall);global_half=obtain(whalf)
            history_all,diag_all=old4.build_tree(gen,disc,contract,wall,cfg,tuple(v[ix['select']] for v in data))
            stagewise,diag_stage=old4.build_tree(gen,disc,contract,whalf,cfg,tuple(v[build_ix] for v in data))
            final,diag_final=history_final(gen,disc,contract,whalf,cfg,tuple(v[build_ix] for v in data))
            mix_stage,choice_stage=choose_mixture([independent,global_half,stagewise],data,mix_ix)
            mix_final,choice_final=choose_mixture([independent,global_half,final],data,mix_ix)
            methods={'independence':independent,'global_all':global_all,'history_stagewise_all':history_all,
                'global_holdin':global_half,'history_stagewise_holdin':stagewise,'history_final_holdin':final,
                'whole_tree_stagewise':mix_stage,'whole_tree_final':mix_final}
            for method,tree in methods.items():
                score=offline3.score_tree(tree,data,ix['test']);diag=diagnose(tree)
                if diag['max_coherence_error']>3e-9 or diag['root_leaf_error']>3e-9:raise AssertionError('Coherence contract failed')
                mixture=method.startswith('whole_tree');full=method.endswith('_all');hist='history' in method or mixture
                if mixture:w=choice_stage['weights'] if method=='whole_tree_stagewise' else choice_final['weights']
                else:w=[np.nan,np.nan,np.nan]
                rows.append(dict(dgp=dgp,prior_mode='common',contract_source=source,seed=seed,method=method,
                    final_log_loss=score['log_score'],prior_log_loss=score['prior_log_score'],stage1_log_loss=score['stage1_log_score'],
                    event1_log_loss=score['event1_log_score'],event2_log_loss=score['event2_log_score'],final_brier=score['brier'],
                    event_gain=score['prior_log_score']-score['log_score'],**diag,
                    independence_weight=w[0],global_weight=w[1],history_weight=w[2],
                    historical_labels=fitlog['total_historical_labels'],conditional_fit_labels=fitlog['conditional_labels'],contract_prior_labels=fitlog['prior_reserve_labels'],
                    history_build_labels=len(ix['select']) if full and hist else len(build_ix) if hist else 0,
                    mixture_selection_labels=len(mix_ix) if mixture else 0,global_selection_labels=len(ix['select']) if full else len(build_ix),
                    whole_tree_mixture_candidates=15 if mixture else 0,
                    leaf_candidate_evaluations=diag_final['leaf_candidate_evaluations'] if method in ('history_final_holdin','whole_tree_final') else cfg['contexts']*cfg['release_events']*15 if hist else 0,
                    test_labels_used_for_selection=0,issued_tree_mutations=0))
            details.append(dict(dgp=dgp,seed=seed,contract_source=source,fit=fitlog,all_weights=wall,holdin_weights=whalf,
                mixture_stagewise=choice_stage,mixture_final=choice_final,final_history=diag_final,stagewise_history=diag_stage['choices'],
                construction_last=int(build_ix[-1]),mixture_first=int(mix_ix[0]),mixture_last=int(mix_ix[-1]),test_first=int(ix['test'][0])))
        print(f'offline v5 {dgp} seed={seed} done',flush=True)
    return packaged(rows,['dgp','prior_mode','contract_source'],['independence','global_all','history_stagewise_all','global_holdin','history_stagewise_holdin','whole_tree_stagewise'],
        ['final_log_loss','stage1_log_loss','event_gain','max_event_response_tv','mean_event_response_tv'],decisions=details)
