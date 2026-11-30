"""Post-main geometry clarification, with its own pre-run lock and new seeds.

The main run is retained unchanged. This addresses a discovered limitation:
if all lower endpoints respect a lower support, that support alone leaves the
relative-score hull unchanged. A proper same-information conditional Gaussian
reference is included for a newly observed deterministic meter interval.
"""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import argparse
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.special import softmax
from scipy.stats import t
from methods import v2,v3,relative_score_vertices,project_hull

HERE=Path(__file__).resolve().parent
SEEDS=[5011,5081,5153,5227,5297,5381,5449,5521]
SPEC={'seeds':SEEDS,'offset':2800000,'issues_per_seed':128,'alpha':.2,
      'meter_bin_width':.5,'per_expert_hint_noise_sd':.7,
      'scope':'New post-main geometry pilot, no online optimizer or calibration claim',
      'information':'A deterministic meter interval costs one extra observation, is valid by construction, and is available to every method in the meter experiment.',
      'strong_baseline':'Gaussian conditioned on that same meter interval; positive quadrature split at all score breakpoints.'}


def project_verified(hint,vertices):
    """Keep a verified feasible hint unchanged, then solve the projection QP."""
    h=np.asarray(hint);v=np.asarray(vertices)
    matrix=np.vstack([np.ones(len(v)),v.T]);target=np.r_[1.,h]
    feasible=linprog(np.zeros(len(v)),A_eq=matrix,b_eq=target,bounds=(0.,1.),method='highs',
                    options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if feasible.success and np.max(np.abs(matrix@feasible.x-target))<1e-10:
        return h.copy(),0.
    return project_hull(h,v)


def bounded_gaussian_score(mean,sigma,bounds,alpha,lower,upper):
    """Positive Gauss-Legendre quadrature on piecewise-smooth score segments."""
    nodes,weights=np.polynomial.legendre.leggauss(12)
    cuts=np.unique(np.r_[lower,upper,bounds[(bounds>lower)&(bounds<upper)]])
    ys=[];logw=[]
    for a,b in zip(cuts[:-1],cuts[1:]):
        x=(a+b)/2+(b-a)/2*nodes
        ys.extend(x);logw.extend(np.log(weights*(b-a)/2)-.5*((x-mean)/sigma)**2)
    ys=np.array(ys);w=softmax(logw)
    scores=v2.interval_score(ys[:,None],bounds[None,:,0],bounds[None,:,1],alpha)
    return w@scores


def audit():
    rng=np.random.default_rng(798621)
    maximum=0.
    for _ in range(100):
        lo=rng.uniform(0,3,6);b=np.column_stack([lo,lo+rng.uniform(.1,2,6)])
        a=relative_score_vertices(b,.2,0,np.inf);r=relative_score_vertices(b,.2,-np.inf,np.inf)
        distances=np.linalg.norm(a[:,None,:]-r[None,:,:],axis=-1)
        # Floating rounding can retain two numerically identical vertices.
        assert max(distances.min(axis=0).max(),distances.min(axis=1).max())<3e-12
        s=v3.expected_interval_score(-3.,2.,b[:,0],b[:,1],.2);h=s-s[0]
        p,k=project_verified(h,a);maximum=max(maximum,float(np.sum((p-h)**2)))
    assert maximum<1e-8
    return {'random_hull_identity_checks':100,'raw_gaussian_noop_max_movement_squared':maximum,
            'claim':'All L_k>=a with common alpha implies C_[a,infinity)=C_R.'}


def run(output):
    lock=json.loads((HERE/'geometry_lock.json').read_text())
    assert lock['source_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    assert lock['spec']==SPEC
    output.mkdir(parents=True,exist_ok=False)
    checks=audit();rows=[]
    for seed in SEEDS:
        rng=np.random.default_rng(SPEC['offset']+seed)
        for i in range(SPEC['issues_per_seed']):
            c=rng.uniform(.4,2.,6)
            b=np.column_stack([np.maximum(0,c-rng.uniform(.2,1.,6)),c+rng.uniform(.2,1.2,6)])
            y=float(rng.lognormal(.2,.6));mu=y+rng.normal(0,.9)
            lower=np.floor(y/.5)*.5;upper=lower+.5
            vertices=relative_score_vertices(b,.2,lower,upper)
            raw=v3.expected_interval_score(mu,.9,b[:,0],b[:,1],.2)
            coherent=bounded_gaussian_score(mu,.9,b,.2,lower,upper)
            noisy=coherent+rng.normal(0,.7,6)
            truth=v2.interval_score(y,b[:,0],b[:,1],.2);truth-=truth[0]
            for family,scores in [('raw_gaussian',raw),('meter_conditioned_gaussian',coherent),('inconsistent_conditioned_hints',noisy)]:
                h=scores-scores[0];p,k=project_verified(h,vertices)
                before=float(np.sum((h-truth)**2));after=float(np.sum((p-truth)**2));movement=float(np.sum((p-h)**2))
                rows.append(dict(seed=seed,issue_id=i,hint_family=family,relative_error_before=before,relative_error_after=after,
                                 projection_movement_squared=movement,kkt_residual=k,
                                 numerical_certificate_error=after+movement-before-2*k,extra_meter_observations=1))
    d=pd.DataFrame(rows);d.to_csv(output/'per_issue.csv',index=False)
    s=d.groupby(['seed','hint_family']).mean(numeric_only=True).reset_index();s.to_csv(output/'per_seed.csv',index=False)
    comparisons=[]
    baseline=s[s.hint_family=='meter_conditioned_gaussian'].set_index('seed').relative_error_before
    for family,g in s.groupby('hint_family'):
        g=g.set_index('seed')
        for label,delta in [('projected_minus_unprojected',g.relative_error_after-g.relative_error_before),
                            ('projected_minus_conditioned_gaussian',g.relative_error_after-baseline)]:
            z=delta.to_numpy();half=t.ppf(.975,7)*z.std(ddof=1)/np.sqrt(8)
            comparisons.append(dict(hint_family=family,comparison=label,mean_difference=z.mean(),t95_lower=z.mean()-half,
                                    t95_upper=z.mean()+half,wins=int((z< -1e-10).sum()),n=8))
    pd.DataFrame(comparisons).to_csv(output/'paired.csv',index=False)
    assert d.numerical_certificate_error.max()<1e-7
    noop=d[d.hint_family=='meter_conditioned_gaussian'].projection_movement_squared.max()
    assert noop<1e-8
    summary={'checks':checks,'rows':len(d),'seeds':SEEDS,'spec':SPEC,
             'conditional_coherent_noop_max_movement_squared':float(noop),
             'max_numerical_certificate_error':float(d.numerical_certificate_error.max()),
             'post_main_analysis':True,'main_run_changed':False,'lock':lock}
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({'rows':len(d),'checks':checks,'conditional_noop_squared':float(noop)}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path);p.add_argument('--lock',action='store_true');args=p.parse_args()
    if args.lock:
        audit()
        path=HERE/'geometry_lock.json'
        if path.exists():raise FileExistsError(path)
        path.write_text(json.dumps({'locked_utc':datetime.now(timezone.utc).isoformat(),
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'spec':SPEC,
            'revision':'Numerical membership-preservation fix after initial addendum noop failure; seeds, DGP, objective and comparisons unchanged. Initial source/results preserved.'},indent=2)+'\n')
        print('Geometry addendum locked before new seeds')
    else:
        if args.output is None:raise ValueError('--output required')
        run(args.output)
