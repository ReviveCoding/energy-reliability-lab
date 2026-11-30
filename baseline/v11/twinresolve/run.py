import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import sys
sys.dont_write_bytecode=True
import argparse,hashlib,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from methods import ROOT,oldcore,olddata,future9,v4,compute_case,metrics
sys.path.insert(0,str(ROOT/'v11/integration'))
from stats import contrast,holm
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def hashes():
    paths=list(HERE.glob('*.py'))+[HERE/'protocol.json',ROOT/'v11/integration/stats.py']
    if (HERE/'selected_parameters.json').exists():paths.append(HERE/'selected_parameters.json')
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}
def cases(seed,cfg,development):
    result=[]
    for rho in cfg['rhos']:
        c=cfg.copy();c['controlled_test_n']+=cfg['warmup_origins']
        cal,y,p=future9.controlled_data(seed,rho,c)
        result.append(dict(track='controlled',condition=f'rho_{rho:g}',cal=cal,y=y,scale=1.,centers=None))
    for case in olddata.load_tracks(ROOT/'v10/twinresolve'/('prepared_development' if development else 'prepared_final')):
        case['track']='development_external' if development else 'external';result.append(case)
    return result
def worker(args):
    seed,development,outstr=args;out=Path(outstr);cfg=json.loads((HERE/'protocol.json').read_text());start=time.perf_counter()
    ck=out/'checkpoints'/f'seed{seed}';ck.mkdir(parents=True,exist_ok=False)
    variants=cfg['development_variants'] if development else json.loads((HERE/'selected_parameters.json').read_text())['final_variants']
    rows=[];phases=[];logs=[];fits=[]
    for did,case in enumerate(cases(seed,cfg,development)):
        cal,y,scale,centers=case['cal'],case['y'],case['scale'],case['centers'];params={}
        for name,fun in [('latent',lambda v:oldcore.fit_latent(v,cfg['latent_maxiter'])),('ar1',oldcore.fit_ar1)]:params[name],fit=fun(cal);fits.append(dict(seed=seed,condition=case['condition'],role=name,**fit))
        for scenario in cfg['scenarios']:
            cr,releases=v4.make_releases(cal,y,seed+cfg['revision_rng_offset']+did*10000,cfg,'independent')
            if scenario=='release_bias_shift':releases[cfg['warmup_origins']+(len(y)-cfg['warmup_origins'])//2:]+=cfg['release_bias']
            b,pred,diag,fitlogs=compute_case(cal,y,scale,centers,releases,cr,cfg,variants,params)
            keys=dict(seed=seed,track=case['track'],condition=case['condition'],scenario=scenario)
            warm=cfg['warmup_origins'];yy=y[warm:];cc=None if centers is None else centers[warm:]
            for method,bb in b.items():
                bb=bb[warm:];rows.append(keys|dict(method=method,**metrics(yy,bb,cfg['alpha'],scale,cc)))
                for phase,lo,hi in [('first_24',0,24),('first_120',0,120),('first_half',0,len(yy)//2),('second_half',len(yy)//2,len(yy))]:
                    phases.append(keys|dict(method=method,phase=phase,**metrics(yy[lo:hi],bb[lo:hi],cfg['alpha'],scale,None if cc is None else cc[lo:hi])))
            logs.extend(keys|r for r in diag)
            for f in fitlogs:fits.append(dict(seed=seed,condition=case['condition'],role='historical_split',**f))
            safe=case['condition']+'__'+scenario
            np.savez_compressed(ck/(safe+'.npz'),y=y,scale=np.array(scale),centers=np.zeros(len(y)) if centers is None else centers,
               physical_support=np.array(centers is not None),dist_latent=pred['latent'],**b)
    for fn,items in [('per_seed.csv',rows),('phase_per_seed.csv',phases),('optimizer.csv',logs),('distribution_fits.csv',fits)]:pd.DataFrame(items).to_csv(ck/fn,index=False)
    result=dict(seed=seed,seconds=time.perf_counter()-start,n_metric_rows=len(rows),optimizer_failures=sum(not r['success'] for r in logs))
    (ck/'summary.json').write_text(json.dumps(result,indent=2)+'\n');return result
def summarize(out,cfg,development):
    for fn in ['per_seed.csv','phase_per_seed.csv','optimizer.csv','distribution_fits.csv']:
        pd.concat([pd.read_csv(p) for p in sorted((out/'checkpoints').glob('*/'+fn))],ignore_index=True).to_csv(out/fn,index=False)
    d=pd.read_csv(out/'per_seed.csv')
    if development:
        p=d.pivot(index=['seed','track','condition','scenario'],columns='method',values='mean_interval_score')
        phase=pd.read_csv(out/'phase_per_seed.csv');e=phase[phase.phase=='first_120'].pivot(index=['seed','track','condition','scenario'],columns='method',values='mean_interval_score')
        scores=[]
        for method,v in cfg['development_variants'].items():
            ratios=(p[method]/p.latent_direct).groupby('track').mean();early=(e[method]/e.latent_direct).groupby('track').mean()
            scores.append(dict(method=method,objective=float(ratios.mean()),max_track_ratio=float(ratios.max()),max_early_track_ratio=float(early.max()),feasible=bool(early.max()<=1.02)))
        byname={r['method']:r for r in scores}
        def choose(kind):
            eligible=[r for r in scores if cfg['development_variants'][r['method']]['kind']==kind]
            return min(eligible,key=lambda r:(r['objective'],-cfg['development_variants'][r['method']]['penalty_rate']))['method']
        gl,co=choose('global'),choose('conditional')
        eligible=[r for r in scores if r['method'] in [gl,co,'zero'] and r['feasible']]
        best=min(eligible,key=lambda r:(r['objective'],0 if r['method']=='zero' else 1))['method']
        variants={'latent_pinball_global':cfg['development_variants'][gl],'latent_pinball_conditional':cfg['development_variants'][co],'latent_selected':cfg['development_variants'][best]}
        payload=dict(final_variants=variants,selected_global=gl,selected_conditional=co,selected_primary=best,development_scores=scores,
          development_results_sha256=sha(out/'per_seed.csv'),selection='equal track mean ratio, first120 score guard<=1.02; direct zero eligible; no final-result choice')
        (HERE/'selected_parameters.json').write_text(json.dumps(payload,indent=2)+'\n');print(json.dumps(payload),flush=True)
    else:
        rows=[]
        for track,g in d.groupby('track'):
            for a,b in cfg['primary_pairs']:
                aa=g[g.method==a].groupby('seed').mean_interval_score.mean();bb=g[g.method==b].groupby('seed').mean_interval_score.mean()
                rows.append(contrast(aa,bb,a,b,track,'twin_'+track+'_4',len(cfg['primary_pairs'])))
        primary=holm(rows);primary.to_csv(out/'primary_comparisons.csv',index=False)
        d.groupby(['track','condition','scenario','method']).mean(numeric_only=True).reset_index().to_csv(out/'aggregate.csv',index=False)
        main=primary[(primary.candidate=='latent_selected')&(primary.reference=='latent_direct')]
        decision=dict(promote_all_tracks=bool((main.practical_confirmed&(main.p_t_holm<.05)).all()),
          evidence_unit='simulation/release seed; external results conditional on reused fixed one-household targets and base model',
          formal_coverage_guarantee=False,issued_history_only=True,delay=24,reused_final_target_data=True,production_deployment=False)
        (out/'decision.json').write_text(json.dumps(decision,indent=2)+'\n');print(json.dumps(decision),flush=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['development','final','reproduce'],required=True);ap.add_argument('--workers',type=int,default=2);ap.add_argument('--out');a=ap.parse_args()
    cfg=json.loads((HERE/'protocol.json').read_text());out=Path(a.out) if a.out else HERE/('results' if a.mode=='final' else a.mode)
    out.mkdir(parents=True,exist_ok=False);(out/'checkpoints').mkdir();lock=hashes();(out/'execution_lock.json').write_text(json.dumps(lock,indent=2)+'\n')
    development=a.mode=='development';seeds=cfg['development_seeds'] if development else cfg['final_seeds']
    if not development:
        assert hashes()==json.loads((HERE/'protocol_lock.json').read_text())
        if a.mode=='reproduce':seeds=seeds[:1]
    progress=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for result in pool.map(worker,[(s,development,str(out)) for s in seeds]):
            progress.append(result);(out/'PROGRESS.json').write_text(json.dumps(progress,indent=2)+'\n');print(json.dumps(result),flush=True)
    assert lock==hashes()
    if a.mode!='reproduce':summarize(out,cfg,development)
    else:
        for fn in ['per_seed.csv','phase_per_seed.csv','optimizer.csv','distribution_fits.csv']:
            pd.concat([pd.read_csv(p) for p in sorted((out/'checkpoints').glob('*/'+fn))],ignore_index=True).to_csv(out/fn,index=False)
if __name__=='__main__':main()
