"""Finite joint confidence constraints with explicit baseline-relative abstention."""
from __future__ import annotations
from collections import deque
import hashlib,json,math
import numpy as np
from scipy.optimize import linprog
from scipy.stats import beta
from common import normalize,packaged,load_module,LAB
from offline import truth_tables
old4=load_module('online_v4_readonly_v5',LAB/'v4/market_signal/online.py')
generate_stream,tree_from_full,tree_hash,coherence=old4.generate_stream,old4.tree_from_full,old4.tree_hash,old4.coherence
METHODS=('mature_joint','spectral_joint','joint_set_stable','joint_set_agnostic')
SCENARIOS=old4.SCENARIOS


def binomial_interval(count,n,alpha):
    if n<0 or count<0 or count>n or not 0<alpha<1:raise ValueError('Invalid binomial arguments')
    if n==0:return 0.,1.
    low=0. if count==0 else float(beta.ppf(alpha/2,count,n-count+1))
    high=1. if count==n else float(beta.ppf(1-alpha/2,count+1,n-count))
    return low,high


def confidence_bounds(law_counts,pending_counts,delta,agnostic=False):
    law_counts=np.asarray(law_counts,int);pending_counts=np.asarray(pending_counts,int);E,B=law_counts.shape
    cell_alpha=delta/(E*B+E);low=np.zeros((E,B));high=np.ones((E,B))
    if not agnostic:
        for y in range(B):
            n=int(law_counts[:,y].sum())
            for e in range(E):low[e,y],high[e,y]=binomial_interval(int(law_counts[e,y]),n,cell_alpha)
    n=int(pending_counts.sum());rlo=np.zeros(E);rhi=np.ones(E)
    for e in range(E):rlo[e],rhi[e]=binomial_interval(int(pending_counts[e]),n,cell_alpha)
    return low,high,rlo,rhi


class JointSet:
    def __init__(self,low,high,rlo,rhi):
        self.low=np.asarray(low,float);self.high=np.asarray(high,float);self.rlo=np.asarray(rlo,float);self.rhi=np.asarray(rhi,float)
        E,B=self.low.shape;self.shape=(E,B);n=E*B;rows=[];rhs=[]
        if self.high.shape!=(E,B) or self.rlo.shape!=(E,) or self.rhi.shape!=(E,):raise ValueError('Shape mismatch')
        if np.any(self.low>self.high) or np.any(self.rlo>self.rhi):raise ValueError('Inverted confidence limits')
        for e in range(E):
            row=np.zeros(n);row[e*B:(e+1)*B]=1;rows.extend((row,-row));rhs.extend((self.rhi[e],-self.rlo[e]))
            for y in range(B):
                col=np.zeros(n);col[y::B]=1;unit=np.zeros(n);unit[e*B+y]=1
                rows.extend((unit-self.high[e,y]*col,-unit+self.low[e,y]*col));rhs.extend((0.,0.))
        self.A=np.array(rows);self.b=np.array(rhs);self.eq=np.ones((1,n));self.beq=np.ones(1);self.calls=0
        self.solution=self.solve(np.zeros(n));self.empty=not self.solution.success

    def solve(self,c):
        self.calls+=1
        return linprog(np.asarray(c).reshape(-1),A_ub=self.A,b_ub=self.b,A_eq=self.eq,b_eq=self.beq,bounds=(0,None),method='highs')

    def contains(self,Q,tol=2e-8):
        q=np.asarray(Q).reshape(-1)
        return bool(abs(q.sum()-1)<=tol and q.min()>=-tol and np.max(self.A@q-self.b)<=tol)

    def prior_intervals(self):
        if self.empty:return None
        E,B=self.shape;intervals=[]
        for y in range(B):
            c=np.zeros(E*B);c[y::B]=1;lo=self.solve(c);hi=self.solve(-c)
            if not lo.success or not hi.success:raise RuntimeError('Feasible LP failed while extracting prior bounds')
            intervals.append((float(lo.fun),float(-hi.fun)))
        return np.asarray(intervals)

    def upper_difference(self,Q0,Q1,alpha):
        if self.empty:return None
        qa=normalize((1-alpha)*Q0+alpha*Q1);q0=normalize(Q0)
        if np.any(qa<=0) or np.any(q0<=0):raise ValueError('Positive forecasts required')
        result=self.solve(-np.log(q0/qa).reshape(-1))
        if not result.success:raise RuntimeError('Feasible LP failed while evaluating risk bound')
        return float(-result.fun)


def robust_gate(Q0,Q1,region,alphas,margin):
    if region.empty:return 0.,dict(status='empty_set',baseline_feasible=False,upper=0.,evaluated=0)
    if region.contains(Q0):
        # At Q0, the loss difference is a nonnegative conditional KL. No alpha
        # can have strictly negative worst-case difference on this region.
        return 0.,dict(status='baseline_feasible',baseline_feasible=True,upper=0.,evaluated=0)
    values=[(0.,0.)]
    for alpha in alphas:
        if alpha>0:values.append((region.upper_difference(Q0,Q1,alpha),alpha))
    upper,alpha=min(values)
    if upper>=-margin:alpha=0.
    return float(alpha),dict(status='adopted' if alpha else 'no_robust_gain',baseline_feasible=False,upper=float(upper),evaluated=len(values)-1)


def true_joint(cfg,scenario,g,time):
    priors,laws=truth_tables(cfg);p=priors[g];E=cfg['release_events'];after=time>=int(cfg['stream_episodes']*cfg['shift_fraction'])
    A=np.einsum('be,bf->efb',laws[0][g],laws[1][g]).reshape(E*E,-1)
    changed=.2*p+.8*p[::-1]
    if after and scenario=='indistinguishable_law':return np.outer(A@changed,p)
    if after and scenario in ('prior_shift','both_shift','indistinguishable_prior'):p=changed
    if after and scenario in ('release_shift','both_shift'):
        l1=.2*laws[0][g]+.8*np.roll(laws[0][g],1,axis=1);l2=.2*laws[1][g]+.8*np.roll(laws[1][g],1,axis=1)
        A=np.einsum('be,bf->efb',l1,l2).reshape(E*E,-1)
    return A*p[None]


class Model(old4.Model):
    def __init__(self,fit,cfg,method):
        super().__init__(fit,cfg,'mature_joint' if method.startswith('joint_set') else method);self.requested_method=method
        G,B,E=cfg['contexts'],cfg['target_bins'],cfg['release_events'];self.raw=np.zeros((G,E*E,B),int);self.history=deque()
        for g,y,a,b in zip(*fit):self.add_raw(int(g),int(a)*E+int(b),int(y))

    def add_raw(self,g,e,y):
        self.history.append((g,e,y));self.raw[g,e,y]+=1
        while len(self.history)>self.cfg['law_window']:
            oldg,olde,oldy=self.history.popleft();self.raw[oldg,olde,oldy]-=1

    def receive(self,kind,origin,time,g,e1=None,e2=None,y=None):
        super().receive(kind,origin,time,g,e1,e2,y)
        if kind=='y':self.add_raw(g,e1*self.cfg['release_events']+e2,y)

    def issue(self,g,time):
        tree,old_diag=super().issue(g,time);diag=dict(checked=False,status='not_scheduled',alpha=0.,empty_set=False,baseline_feasible=False,
            mean_prior_width=np.nan,pending_raw_count=0,law_raw_count=int(self.raw[g].sum()),lp_calls=0,upper=np.nan)
        if not self.requested_method.startswith('joint_set') or time%self.cfg['check_every']:return tree,diag,None
        E=self.cfg['release_events'];B=self.cfg['target_bins'];counts=np.zeros(E*E,int);weighted=np.zeros(E*E)
        for origin,record in self.pending.items():
            if record['g']==g and 'e2' in record:
                assert origin+self.cfg['event2_delay']<=time<origin+self.cfg['target_delay']
                event=record['e1']*E+record['e2'];counts[event]+=1;weighted[event]+=self.cfg['forgetting_factor']**(time-origin)
        A=self.operator(g);p=tree['p0'];candidate,_=old4.shrink_prior(p,A,weighted,self.cfg,True);Q0=A*p[None];Q1=A*candidate[None]
        nchecks=math.ceil(self.cfg['stream_episodes']/self.cfg['check_every'])
        bounds=confidence_bounds(self.raw[g],counts,self.cfg['confidence_global_delta']/nchecks,self.requested_method.endswith('agnostic'))
        region=JointSet(*bounds);intervals=region.prior_intervals()
        alpha,gate=robust_gate(Q0,Q1,region,self.cfg['gate_alphas'],self.cfg['practical_margin'])
        output=tree_from_full(((1-alpha)*Q0+alpha*Q1).reshape(E,E,B))
        diag.update(checked=True,alpha=alpha,empty_set=region.empty,mean_prior_width=float(np.diff(intervals,axis=1).mean()) if intervals is not None else np.nan,
            pending_raw_count=int(counts.sum()),lp_calls=region.calls,**gate)
        return output,diag,region


def replay(fit,stream,cfg,method,scenario,keep_trace):
    model=Model(fit,cfg,method);gs,ys,e1,e2=stream;n=len(gs);dy=cfg['target_delay'];d1=cfg['event1_delay'];d2=cfg['event2_delay']
    issued={};forecasts=np.empty((n,cfg['target_bins']));roots=np.empty_like(forecasts);trace=[];hashes=[];checks=[];maxerror=0.
    for time in range(n+dy):
        model.discount();u=time-dy
        if 0<=u<n:
            model.receive('y',u,time,int(gs[u]),int(e1[u]),int(e2[u]),int(ys[u]));assert tree_hash(issued[u]['tree'])==issued[u]['hash'];del issued[u]
        u=time-d2
        if 0<=u<n:
            tree=issued[u]['tree'];forecasts[u]=tree['q2'][e1[u],e2[u]];assert tree_hash(tree)==issued[u]['hash']
            model.receive('e2',u,time,int(gs[u]),int(e1[u]),int(e2[u]))
        u=time-d1
        if 0<=u<n:model.receive('e1',u,time,int(gs[u]),int(e1[u]))
        if time<n:
            tree,diag,region=model.issue(int(gs[time]),time);h=tree_hash(tree);issued[time]=dict(tree=tree,hash=h);hashes.append(h);roots[time]=tree['p0'];maxerror=max(maxerror,coherence(tree))
            if diag['checked']:
                # Evaluation-only truth is deliberately outside the model/decision API.
                diag['oracle_truth_contained_diagnostic']=region.contains(true_joint(cfg,scenario,int(gs[time]),time));checks.append(diag)
            if keep_trace:trace.append(dict(origin=time,method=method,tree_sha256=h,**diag))
    assert not issued and not model.pending
    loss=-np.log(forecasts[np.arange(n),ys]);ploss=-np.log(roots[np.arange(n),ys]);shift=int(n*cfg['shift_fraction']);checked_ix=np.arange(0,n,cfg['check_every']);postchecks=checked_ix[checked_ix>=shift]
    usable=[d for d in checks if not d['empty_set']]
    result=dict(final_log_loss=float(loss.mean()),post_log_loss=float(loss[shift:].mean()),early_post_log_loss=float(loss[shift:shift+64].mean()),
        pre_log_loss=float(loss[:shift].mean()),checked_post_log_loss=float(loss[postchecks].mean()),post_prior_log_loss=float(ploss[shift:].mean()),
        max_coherence_error=maxerror,issued_tree_mutations=0,target_receipts=model.target_receipts,event_receipts=model.event_receipts,
        scheduled_checks=len(checks),adoptions=sum(d['alpha']>0 for d in checks),empty_sets=sum(d['empty_set'] for d in checks),
        baseline_feasible_sets=sum(d['baseline_feasible'] for d in checks),
        mean_prior_width=float(np.mean([d['mean_prior_width'] for d in usable])) if usable else None,
        mean_pending_raw_count=float(np.mean([d['pending_raw_count'] for d in checks])) if checks else None,
        observed_set_contains_truth_fraction=float(np.mean([d['oracle_truth_contained_diagnostic'] for d in checks])) if checks else None,
        total_lp_calls=sum(d['lp_calls'] for d in checks),global_delta=cfg['confidence_global_delta'] if checks else None,
        confidence_assumptions='stationary conditional law and local target prior; simultaneous planned checks' if checks else 'no confidence set',
        current_law_oracle_used_for_prediction=False)
    return result,trace,hashes


def run_online(cfg,seeds,offset):
    rows=[];trace=[];details=[]
    for seed in seeds:
        paired={}
        for scenario in SCENARIOS:
            fit,stream=generate_stream(offset+seed,cfg,scenario)
            for method in METHODS:
                scores,part,hashes=replay(fit,stream,cfg,method,scenario,seed==seeds[0]);rows.append(dict(scenario=scenario,seed=seed,method=method,**scores))
                trace.extend(dict(seed=seed,scenario=scenario,**d) for d in part)
                if scenario.startswith('indistinguishable'):paired[(scenario,method)]=hashes
        first=int(cfg['shift_fraction']*cfg['stream_episodes']);last=first+cfg['target_delay']
        for method in METHODS:
            same=paired[('indistinguishable_prior',method)][first:last]==paired[('indistinguishable_law',method)][first:last]
            if not same:raise AssertionError('Learner distinguished equal observed histories')
            details.append(dict(seed=seed,method=method,indistinguishable_until_first_matured_label=True,origins_checked=last-first))
        print(f'online v5 seed={seed} done',flush=True)
    return packaged(rows,['scenario'],['mature_joint','spectral_joint'],['post_log_loss','early_post_log_loss','checked_post_log_loss','post_prior_log_loss','adoptions','mean_prior_width','observed_set_contains_truth_fraction'],trace=trace,decisions=details)


def run_information(cfg,seeds,offset):
    rows=[];details=[];priors,laws=truth_tables(cfg);p0=priors[0];p1=.2*p0+.8*p0[::-1];E=cfg['release_events']**2;B=cfg['target_bins']
    weak=np.einsum('be,bf->efb',laws[0][0],laws[1][0]).reshape(E,B);strong=np.full((E,B),.2/E)
    for y in range(B):strong[y,y]+=.8
    for seed in seeds:
      for operator,A in [('weak_original',weak),('strong_control',strong)]:
       for law_n in (128,2048):
        law_rng=np.random.default_rng(offset+seed+law_n);law_counts=np.stack([law_rng.multinomial(law_n,A[:,y]) for y in range(B)],axis=1);Ahat=(law_counts+1)/(law_n+E)
        for n in (8,128,2048):
         for scenario in ('stable','prior_shift','same_events_law_shift'):
            truth=A*p0[None] if scenario=='stable' else A*p1[None] if scenario=='prior_shift' else np.outer(A@p1,p0)
            # Same pending histogram for the two non-stable worlds.
            rng=np.random.default_rng(offset+seed+law_n*100+n*7+(0 if scenario=='stable' else 1));counts=rng.multinomial(n,truth.sum(1))
            candidate,_=old4.shrink_prior(p0,Ahat,counts,cfg,True);Q0=Ahat*p0[None];Q1=Ahat*candidate[None]
            proposals={'mature_baseline':(Q0,dict(alpha=0.,status='baseline')),'spectral':(Q1,dict(alpha=1.,status='plugin'))}
            logs={}
            for mode in ('stable','agnostic'):
                region=JointSet(*confidence_bounds(law_counts,counts,.05,mode=='agnostic'));intervals=region.prior_intervals();alpha,gate=robust_gate(Q0,Q1,region,cfg['gate_alphas'],cfg['practical_margin'])
                logs[mode]=dict(**gate,alpha=alpha,empty_set=region.empty,mean_prior_width=float(np.diff(intervals,axis=1).mean()) if intervals is not None else None,
                    truth_contained_diagnostic=region.contains(truth),lp_calls=region.calls)
                proposals['joint_set_'+mode]=((1-alpha)*Q0+alpha*Q1,logs[mode])
            for method,(Q,info) in proposals.items():
                score=-float(np.sum(truth*np.log(normalize(Q))))
                rows.append(dict(operator=operator,law_samples_per_class=law_n,pending_observations=n,scenario=scenario,seed=seed,method=method,
                    expected_log_loss=score,alpha=info['alpha'],status=info['status'],historical_label_cost=law_n*B,event_cost=n,
                    mean_prior_width=info.get('mean_prior_width'),truth_contained_diagnostic=info.get('truth_contained_diagnostic'),
                    empty_set=info.get('empty_set'),known_true_law_used_for_prediction=False))
            details.append(dict(operator=operator,law_samples_per_class=law_n,pending_observations=n,scenario=scenario,seed=seed,diagnostics=logs,
                smallest_contrast_singular=float(np.linalg.svd(A@old4.contrast_basis(B),compute_uv=False).min())))
    return packaged(rows,['operator','law_samples_per_class','pending_observations','scenario'],['mature_baseline','spectral'],['expected_log_loss','alpha','mean_prior_width'],decisions=details)
