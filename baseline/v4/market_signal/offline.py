from __future__ import annotations
import numpy as np
from common import offline3,old,normalize,packaged

truth_tables=offline3.truth_tables
project_joint=offline3.project_joint

def reserve_indices(cfg):
    ix=offline3.indices(cfg);end=cfg['fit_episodes'];r=cfg['contract_episodes']
    ix['contract']=np.arange(end-r,end);ix['fit']=np.arange(end-r)
    return ix

def fit_sources(data,cfg,ix,prior_mode):
    g,y,e1,e2=data;G,B,E=cfg['contexts'],cfg['target_bins'],cfg['release_events']
    counts=np.zeros((G,E,E,B));f=ix['fit'];np.add.at(counts,(g[f],e1[f],e2[f],y[f]),1)
    reserve=np.zeros_like(counts);r=ix['contract'];np.add.at(reserve,(g[r],e1[r],e2[r],y[r]),1)
    cy=reserve.sum((1,2));shared=normalize(cy+1.)
    disc={}
    for alpha in cfg['smoothing_candidates']:
        A=counts+alpha;A/=A.sum((1,2),keepdims=True)
        prior=shared if prior_mode=='common' else normalize(cy+E*E*alpha)
        disc[alpha]=A*prior[:,None,None,:]
    score=lambda J:offline3.score_tree(offline3.tree_from_joint(J),data,ix['tune'])['log_score']
    alpha=min(disc,key=lambda a:score(disc[a]));D=disc[alpha]
    c1=counts.sum(2).transpose(0,2,1);c2=counts.sum(1).transpose(0,2,1)
    pool1=normalize(c1.sum(0)+1.);pool2=normalize(c2.sum(0)+1.);gen={}
    for strength in cfg['generative_shrinkage_candidates']:
        l1=normalize(c1+strength*pool1[None]);l2=normalize(c2+strength*pool2[None])
        gen[strength]=shared[:,None,None,:]*l1.transpose(0,2,1)[:,:,None,:]*l2.transpose(0,2,1)[:,None,:,:]
    strength=min(gen,key=lambda s:score(gen[s]));GJ=gen[strength]
    direct=dict(p0=shared,rho1=normalize(reserve.sum((2,3))+1.),rho2=normalize(reserve.sum(3)+1.))
    contracts={'G_induced':{k:offline3.tree_from_joint(GJ)[k] for k in ('p0','rho1','rho2')},
               'D_induced':{k:offline3.tree_from_joint(D)[k] for k in ('p0','rho1','rho2')},'independent_reserve':direct}
    return GJ,D,contracts,dict(alpha=alpha,strength=strength,conditional_labels=len(f),prior_reserve_labels=len(r),
        tune_labels=len(ix['tune']),selection_labels=len(ix['select']),total_historical_labels=len(f)+len(r)+len(ix['tune'])+len(ix['select']))

def weights_grid():return [np.array([i,j,4-i-j],float)/4 for i in range(5) for j in range(5-i)]

def joint_components(KG,KD,parent,rho,tol):
    I=np.outer(rho,parent);G,eg,_=project_joint(KG,parent,rho,tol);D,ed,_=project_joint(KD,parent,rho,tol)
    return np.stack((I,G,D)),max(eg,ed)

def mix_components(parts,w):
    w=np.asarray(w,float)
    if w.shape!=(3,) or np.any(w<0) or abs(w.sum()-1)>1e-12:raise ValueError('Simplex weights required')
    return np.einsum('m,mey->ey',w,parts)

def select_local(parts,rho,counts,center,cfg):
    reference=mix_components(parts,center);best=None
    for w in weights_grid():
        J=mix_components(parts,w)
        loss=-float(np.sum(counts*np.log(np.maximum(J,1e-300))))
        penalty=cfg['history_prior_count']*float(np.sum(reference*np.log(np.maximum(reference,1e-300)/np.maximum(J,1e-300))))
        item=(loss+penalty,tuple(w))
        if best is None or item<best:best=item
    return np.asarray(best[1])

def build_tree(gen,disc,contract,weights,cfg,selection_data=None):
    G,E,_,B=gen.shape;p0=contract['p0'].copy();rho1=contract['rho1'].copy();rho2=contract['rho2'].copy()
    q1=np.empty((G,E,B));q2=np.empty((G,E,E,B));choices=[];maxprojection=0.
    counts1=np.zeros((G,E,B));counts2=np.zeros((G,E,E,B))
    if selection_data is not None:
        gs,ys,es1,es2=selection_data;np.add.at(counts1,(gs,es1,ys),1);np.add.at(counts2,(gs,es1,es2,ys),1)
    for g in range(G):
        parts,error=joint_components(gen[g].sum(1),disc[g].sum(1),p0[g],rho1[g],cfg['projection_tolerance']);maxprojection=max(maxprojection,error)
        w=weights if selection_data is None else select_local(parts,rho1[g],counts1[g],weights,cfg)
        J=mix_components(parts,w);q1[g]=normalize(J);choices.append(dict(context=g,history=-1,weights=np.asarray(w).tolist()))
        for e in range(E):
            parts,error=joint_components(gen[g,e],disc[g,e],q1[g,e],rho2[g,e],cfg['projection_tolerance']);maxprojection=max(maxprojection,error)
            w2=weights if selection_data is None else select_local(parts,rho2[g,e],counts2[g,e],weights,cfg)
            q2[g,e]=normalize(mix_components(parts,w2));choices.append(dict(context=g,history=e,weights=np.asarray(w2).tolist()))
    gap1=np.einsum('ge,geb->gb',rho1,q1)-p0
    gap2=np.einsum('gej,gejb->geb',rho2,q2)-q1
    leaf=np.einsum('ge,gej,gejb->gb',rho1,rho2,q2)-p0
    response1=.5*abs(q1-p0[:,None,:]).sum(-1);response2=.5*abs(q2-q1[:,:,None,:]).sum(-1)
    return dict(p0=p0,rho1=rho1,rho2=rho2,q1=q1,q2=q2),dict(
        max_coherence_error=float(max(abs(gap1).max(),abs(gap2).max())),root_leaf_error=float(abs(leaf).max()),
        max_event_response_tv=float(max(response1.max(),response2.max())),mean_event_response_tv=float((np.sum(rho1*response1,axis=1).mean()+np.einsum('ge,gej,gej->g',rho1,rho2,response2).mean())/2),
        max_projection_error=maxprojection,choices=choices)

def run_offline(cfg,seeds,offset):
    rows=[];details=[]
    ix=reserve_indices(cfg);tri=weights_grid();binary5=[np.array([0.,1-l,l]) for l in np.linspace(0,1,5)];binary15=[np.array([0.,1-l,l]) for l in np.linspace(0,1,15)]
    for dgp in ('independent','dependent','null'):
      for seed in seeds:
        data=offline3.generate_data(offset+seed,cfg,dgp)
        for prior_mode in ('source_specific','common'):
            G,D,contracts,fitlog=fit_sources(data,cfg,ix,prior_mode)
            for source,contract in contracts.items():
                cache={}
                def obtain(w):
                    key=tuple(np.round(w,15))
                    if key not in cache:cache[key]=build_tree(G,D,contract,w,cfg)
                    return cache[key]
                def selection_score(w):return offline3.score_tree(obtain(w)[0],data,ix['select'])['log_score']
                wb=min(binary5,key=selection_score);we=min(binary15,key=selection_score);wt=min(tri,key=selection_score)
                specs={'hard_G':np.array([0.,1.,0.]),'hard_D':np.array([0.,0.,1.]),'hard_half':np.array([0.,.5,.5]),
                       'fixed_binary5':wb,'binary_equal15':we,'independence':np.array([1.,0.,0.]),'threeway_global15':wt}
                trees={name:obtain(w) for name,w in specs.items()}
                trees['threeway_history15']=build_tree(G,D,contract,wt,cfg,tuple(x[ix['select']] for x in data))
                for method,(tree,diag) in trees.items():
                    score=offline3.score_tree(tree,data,ix['test']);history=method=='threeway_history15';w=wt if history else specs[method]
                    rows.append(dict(dgp=dgp,prior_mode=prior_mode,contract_source=source,seed=seed,method=method,
                        final_log_loss=score['log_score'],prior_log_loss=score['prior_log_score'],stage1_log_loss=score['stage1_log_score'],
                        event1_log_loss=score['event1_log_score'],event2_log_loss=score['event2_log_score'],
                        final_brier=score.get('brier',None),event_gain=score['prior_log_score']-score['log_score'],
                        max_coherence_error=diag['max_coherence_error'],root_leaf_error=diag['root_leaf_error'],
                        max_event_response_tv=diag['max_event_response_tv'],mean_event_response_tv=diag['mean_event_response_tv'],
                        independence_weight=float(w[0]),generator_weight=float(w[1]),discriminator_weight=float(w[2]),
                        history_independence_fraction=float(np.mean([v['weights'][0]==1 for v in diag['choices']])),
                        weight_search_candidates=15 if method in ('binary_equal15','threeway_global15','threeway_history15') else 5 if method=='fixed_binary5' else 1,
                        node_searches=cfg['contexts']*(1+cfg['release_events']) if history else 0,
                        historical_labels=fitlog['total_historical_labels'],conditional_fit_labels=fitlog['conditional_labels'],contract_prior_labels=fitlog['prior_reserve_labels'],
                        endpoint_hyperparameter_candidates=len(cfg['smoothing_candidates'])+len(cfg['generative_shrinkage_candidates'])))
                details.append(dict(dgp=dgp,seed=seed,prior_mode=prior_mode,contract_source=source,fit=fitlog,
                    selected_binary5=wb.tolist(),selected_binary15=we.tolist(),selected_threeway=wt.tolist(),
                    history_weights=trees['threeway_history15'][1]['choices'],contract_prior=contract['p0'].tolist(),
                    source_is_oracle=False,selection_loss_binary=selection_score(wb),selection_loss_threeway=selection_score(wt)))
        print(f'offline v4 {dgp} seed={seed} done',flush=True)
    metrics=['final_log_loss','prior_log_loss','stage1_log_loss','event1_log_loss','event2_log_loss','event_gain','max_event_response_tv','mean_event_response_tv','history_independence_fraction']
    return packaged(rows,['dgp','prior_mode','contract_source'],['hard_G','fixed_binary5','binary_equal15','independence','threeway_global15'],metrics,decisions=details)
