from __future__ import annotations
import hashlib,json
import numpy as np
from common import normalize,packaged,old
from offline import truth_tables,project_joint

METHODS=('frozen','mature_only','cohort_aligned','naive_two_clock','mature_joint','regularized_joint','spectral_joint')
SCENARIOS=('stable','prior_shift','release_shift','both_shift','indistinguishable_prior','indistinguishable_law')

def contrast_basis(B):
    return np.linalg.qr(np.vstack((np.eye(B-1),-np.ones(B-1))))[0]

def generate_stream(seed,cfg,scenario):
    rng=np.random.default_rng(seed);nf=cfg['fit_episodes'];ns=cfg['stream_episodes'];shift=int(ns*cfg['shift_fraction'])
    priors,laws=truth_tables(cfg);G,B,E=cfg['contexts'],cfg['target_bins'],cfg['release_events']
    gs=rng.integers(G,size=nf+ns);ys=[];e1=[];e2=[]
    for i,g in enumerate(gs):
        after=i>=nf+shift;p=priors[g];pair=scenario.startswith('indistinguishable') and after
        if pair:
            A=np.einsum('be,bf->efb',laws[0][g],laws[1][g]).reshape(E*E,B)
            changed=.2*p+.8*p[::-1];rho=A@changed
            event=int(rng.choice(E*E,p=rho));a,b=divmod(event,E)
            posterior=normalize(A[event]*changed) if scenario=='indistinguishable_prior' else p
            y=int(rng.choice(B,p=posterior))
        else:
            if after and scenario in ('prior_shift','both_shift'):p=.2*p+.8*p[::-1]
            y=int(rng.choice(B,p=p));events=[]
            for law in laws:
                likelihood=law[g,y]
                if after and scenario in ('release_shift','both_shift'):likelihood=.2*likelihood+.8*np.roll(likelihood,1)
                events.append(int(rng.choice(E,p=likelihood)))
            a,b=events
        ys.append(y);e1.append(a);e2.append(b)
    data=gs,np.asarray(ys),np.asarray(e1),np.asarray(e2)
    return tuple(x[:nf] for x in data),tuple(x[nf:] for x in data)

def shrink_prior(prior,A,pending_counts,cfg,spectral=True):
    n=float(np.sum(pending_counts));Q=contrast_basis(len(prior));U,s,Vt=np.linalg.svd(A@Q,full_matrices=False)
    diag=dict(pending_weight=n,singular_values=s.tolist(),retained_directions=int(np.sum(s>=cfg['singular_threshold'])) if spectral else len(s),prior_l1_change=0.)
    if n<=0:return prior.copy(),diag
    expected=A@prior;rho=(pending_counts+cfg['pending_prior_count']*expected)/(n+cfg['pending_prior_count'])
    multiplier=s/(s*s+cfg['inverse_ridge'])
    if spectral:multiplier*=s>=cfg['singular_threshold']
    change=Q@(Vt.T@(multiplier*(U.T@(rho-expected))))
    size=np.abs(change).sum()
    if size>cfg['prior_l1_cap']:change*=cfg['prior_l1_cap']/size
    negatives=change<0;scale=min(1.,float(np.min(prior[negatives]/(-change[negatives])))) if negatives.any() else 1.
    out=normalize(np.maximum(prior+scale*change,1e-15));diag['prior_l1_change']=float(abs(out-prior).sum())
    return out,diag

def tree_hash(tree):
    h=hashlib.sha256()
    for key in ('p0','rho1','rho2','q1','q2'):h.update(np.ascontiguousarray(tree[key]).tobytes())
    return h.hexdigest()

def tree_from_full(J):
    p=J.sum((0,1));r1=J.sum((1,2));q1=normalize(J.sum(1));r2=normalize(J.sum(2));q2=normalize(J)
    return dict(p0=p,rho1=r1,rho2=r2,q1=q1,q2=q2)

def coherence(tree):
    a=np.einsum('e,eb->b',tree['rho1'],tree['q1'])-tree['p0']
    b=np.einsum('ej,ejb->eb',tree['rho2'],tree['q2'])-tree['q1']
    c=np.einsum('e,ej,ejb->b',tree['rho1'],tree['rho2'],tree['q2'])-tree['p0']
    return float(max(abs(a).max(),abs(b).max(),abs(c).max()))

class Model:
    def __init__(self,fit,cfg,method):
        self.cfg=cfg;self.method=method;G,B,E=cfg['contexts'],cfg['target_bins'],cfg['release_events']
        self.cy=np.zeros((G,B));self.c1=np.zeros((G,E));self.c12=np.zeros((G,E,E));self.joint=np.zeros((G,E,E,B))
        g,y,a,b=fit;np.add.at(self.cy,(g,y),1);np.add.at(self.c1,(g,a),1);np.add.at(self.c12,(g,a,b),1);np.add.at(self.joint,(g,a,b,y),1)
        self.pending={};self.receipts=set();self.target_receipts=0;self.event_receipts=0;self.target_updates=0;self.event_insertions=0
        self.maximum_error=0.;self.l1_updates=[];self.pending_sizes=[];self.ranklog=[]

    def discount(self):
        if self.method!='frozen':
            for array in (self.cy,self.c1,self.c12,self.joint):array*=self.cfg['forgetting_factor']

    def receive(self,kind,origin,time,g,e1=None,e2=None,y=None):
        delay={'e1':self.cfg['event1_delay'],'e2':self.cfg['event2_delay'],'y':self.cfg['target_delay']}[kind]
        if time<origin+delay:raise ValueError('Feedback not yet available')
        key=(kind,origin)
        if key in self.receipts:raise ValueError('Duplicate receipt')
        if kind!='y' and y is not None:raise ValueError('Unmatured target must not be supplied')
        self.receipts.add(key);weight=self.cfg['forgetting_factor']**(time-origin)
        if kind=='e1':
            self.event_receipts+=1;self.pending[origin]=dict(g=g,e1=e1)
            if self.method=='naive_two_clock':self.c1[g,e1]+=weight;self.event_insertions+=1
        elif kind=='e2':
            self.event_receipts+=1
            if origin not in self.pending:raise AssertionError('E2 before E1')
            self.pending[origin]['e2']=e2
            if self.method=='naive_two_clock':self.c12[g,e1,e2]+=weight;self.event_insertions+=1
        else:
            self.target_receipts+=1
            if self.method!='frozen':
                self.cy[g,y]+=weight;self.joint[g,e1,e2,y]+=weight;self.target_updates+=1
                if self.method!='naive_two_clock':
                    self.c1[g,e1]+=weight;self.c12[g,e1,e2]+=weight;self.event_insertions+=2
            self.pending.pop(origin)

    def operator(self,g):
        E=self.cfg['release_events'];B=self.cfg['target_bins'];A=(self.joint[g]+self.cfg['pseudocount']).reshape(E*E,B)
        return A/A.sum(0,keepdims=True)

    def issue(self,g,time):
        cfg=self.cfg;E=cfg['release_events'];B=cfg['target_bins'];a=cfg['pseudocount'];p=normalize(self.cy[g]+a)
        diag=dict(pending_weight=0.,singular_values=[],retained_directions=0,prior_l1_change=0.)
        if self.method in ('mature_joint','regularized_joint','spectral_joint'):
            A=self.operator(g);counts=np.zeros(E*E)
            for origin,record in self.pending.items():
                if record['g']==g and 'e2' in record:
                    assert origin+cfg['event2_delay']<=time<origin+cfg['target_delay']
                    counts[record['e1']*E+record['e2']]+=cfg['forgetting_factor']**(time-origin)
            if self.method!='mature_joint':p,diag=shrink_prior(p,A,counts,cfg,self.method=='spectral_joint')
            else:
                s=np.linalg.svd(A@contrast_basis(B),compute_uv=False);diag.update(singular_values=s.tolist(),pending_weight=float(counts.sum()))
            tree=tree_from_full((A*p[None]).reshape(E,E,B))
        else:
            r1=normalize(self.c1[g]+a);r2=normalize(self.c12[g]+a)
            J,_,_=project_joint(self.joint[g].sum(1)+a,p,r1,cfg['projection_tolerance']);q1=normalize(J);q2=np.empty((E,E,B))
            for e in range(E):
                J,_,_=project_joint(self.joint[g,e]+a,q1[e],r2[e],cfg['projection_tolerance']);q2[e]=normalize(J)
            tree=dict(p0=p.copy(),rho1=r1.copy(),rho2=r2.copy(),q1=q1.copy(),q2=q2.copy())
        err=coherence(tree);self.maximum_error=max(self.maximum_error,err)
        self.l1_updates.append(diag['prior_l1_change']);self.pending_sizes.append(diag['pending_weight'])
        if diag['singular_values']:self.ranklog.append(diag['singular_values'])
        return tree,diag

def replay(fit,stream,cfg,method,keep_trace=False):
    model=Model(fit,cfg,method);gs,ys,e1,e2=stream;n=len(gs);dy=cfg['target_delay'];d1=cfg['event1_delay'];d2=cfg['event2_delay']
    issued={};forecasts=np.empty((n,cfg['target_bins']));roots=np.empty_like(forecasts);event1=np.empty(n);event2=np.empty(n);hashes=[];trace=[]
    for time in range(n+dy):
        model.discount()
        u=time-dy
        if 0<=u<n:
            model.receive('y',u,time,int(gs[u]),int(e1[u]),int(e2[u]),int(ys[u]))
            assert tree_hash(issued[u]['tree'])==issued[u]['hash'];del issued[u]
        u=time-d2
        if 0<=u<n:
            tree=issued[u]['tree'];forecasts[u]=tree['q2'][e1[u],e2[u]];event2[u]=-np.log(tree['rho2'][e1[u],e2[u]])
            assert tree_hash(tree)==issued[u]['hash'];model.receive('e2',u,time,int(gs[u]),int(e1[u]),int(e2[u]))
        u=time-d1
        if 0<=u<n:
            tree=issued[u]['tree'];event1[u]=-np.log(tree['rho1'][e1[u]]);model.receive('e1',u,time,int(gs[u]),int(e1[u]))
        if time<n:
            tree,diag=model.issue(int(gs[time]),time);h=tree_hash(tree);issued[time]=dict(tree=tree,hash=h);hashes.append(h);roots[time]=tree['p0']
            if keep_trace:trace.append(dict(method=method,origin=time,issued_time=time,tree_sha256=h,prior=json.dumps(tree['p0'].tolist(),separators=(',',':')),
                event_receipts=model.event_receipts,target_receipts=model.target_receipts,target_insertions=model.target_updates,**{k:diag[k] for k in ('pending_weight','retained_directions','prior_l1_change')}))
    assert not issued and not model.pending
    loss=-np.log(forecasts[np.arange(n),ys]);shift=int(n*cfg['shift_fraction']);ploss=-np.log(roots[np.arange(n),ys])
    metrics=dict(final_log_loss=float(loss.mean()),post_log_loss=float(loss[shift:].mean()),early_post_log_loss=float(loss[shift:shift+64].mean()),
        pre_log_loss=float(loss[:shift].mean()),post_prior_log_loss=float(ploss[shift:].mean()),
        event1_log_loss=float(event1.mean()),event2_log_loss=float(event2.mean()),max_coherence_error=model.maximum_error,
        event_receipts=model.event_receipts,event_count_insertions=model.event_insertions,target_receipts=model.target_receipts,target_insertions=model.target_updates,
        mean_prior_l1_update=float(np.mean(model.l1_updates)),max_prior_l1_update=float(np.max(model.l1_updates)),update_fraction=float(np.mean(np.array(model.l1_updates)>1e-12)),
        mean_pending_weight=float(np.mean(model.pending_sizes)),mean_estimated_smallest_singular=float(np.min(model.ranklog,axis=1).mean()) if model.ranklog else None,
        historical_fit_labels=cfg['fit_episodes'],inverse_parameter_candidates=1,issued_tree_mutations=0)
    return metrics,trace,hashes,forecasts,model

def structural_diagnostics(cfg,seeds,offset):
    priors,laws=truth_tables(cfg);B=cfg['target_bins'];E=cfg['release_events'];Q=contrast_basis(B);rows=[]
    for g in range(cfg['contexts']):
        A1=laws[0][g].T;A12=np.einsum('be,bf->efb',laws[0][g],laws[1][g]).reshape(E*E,B)
        for label,A in [('single',A1),('joint',A12)]:
            s=np.linalg.svd(A@Q,compute_uv=False)
            rows.append(dict(source='true_DGP_oracle_diagnostic_only',seed=-1,context=g,operator=label,rank=int(np.linalg.matrix_rank(A)),
                contrast_rank=int(np.linalg.matrix_rank(A@Q)),min_contrast_singular=float(s.min()),max_contrast_singular=float(s.max()),learner_has_access=False))
    for seed in seeds:
        fit,_=generate_stream(offset+seed,cfg,'stable');model=Model(fit,cfg,'mature_joint')
        for g in range(cfg['contexts']):
            A=model.operator(g);s=np.linalg.svd(A@Q,compute_uv=False)
            rows.append(dict(source='matured_fit_estimate',seed=seed,context=g,operator='joint',rank=int(np.linalg.matrix_rank(A)),
                contrast_rank=int(np.linalg.matrix_rank(A@Q)),min_contrast_singular=float(s.min()),max_contrast_singular=float(s.max()),learner_has_access=True))
    return rows

def run_online(cfg,seeds,offset):
    rows=[];trace=[];details=[];paired_worlds={};aligned={}
    for seed in seeds:
      for scenario in SCENARIOS:
        fit,stream=generate_stream(offset+seed,cfg,scenario)
        for method in METHODS:
            metrics,part,hashes,pred,model=replay(fit,stream,cfg,method,seed==seeds[0])
            rows.append(dict(scenario=scenario,seed=seed,method=method,**metrics))
            trace.extend(dict(scenario=scenario,seed=seed,**x) for x in part)
            if method=='mature_only':aligned[scenario]=pred
            elif method=='cohort_aligned':assert np.array_equal(aligned[scenario],pred)
            if scenario.startswith('indistinguishable'):
                paired_worlds[(seed,scenario,method)]=hashes
        print(f'online v4 {scenario} seed={seed} done',flush=True)
      start=int(cfg['shift_fraction']*cfg['stream_episodes']);stop=start+cfg['target_delay']
      for method in METHODS:
        one=paired_worlds[(seed,'indistinguishable_prior',method)][start:stop]
        two=paired_worlds[(seed,'indistinguishable_law',method)][start:stop]
        assert one==two
        details.append(dict(seed=seed,method=method,identical_event_worlds_unmatured_tree_hashes_equal=True,origins_checked=len(one),comparison_interval=[start,stop]))
    metrics=['post_log_loss','early_post_log_loss','pre_log_loss','post_prior_log_loss','event1_log_loss','event2_log_loss','mean_prior_l1_update','update_fraction']
    return packaged(rows,['scenario'],['frozen','mature_only','naive_two_clock','mature_joint','regularized_joint'],metrics,
                    trace=trace,decisions=details,structural_diagnostics=structural_diagnostics(cfg,seeds,offset))
