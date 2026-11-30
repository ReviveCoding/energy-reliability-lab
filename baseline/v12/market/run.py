import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys
sys.dont_write_bytecode=True
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np,pandas as pd,joblib
from methods import ROOT,v9,v10,study,weighted_risk,STRATEGIES
sys.path.insert(0,str(ROOT/'v11/integration'))
from stats import contrast,holm
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def hashes():
    paths=[HERE/n for n in ('methods.py','run.py','verify.py','protocol.json')]
    paths.extend([ROOT/'v11/market/methods.py',ROOT/'v11/integration/stats.py'])
    if (HERE/'selected_parameters.json').exists():paths.append(HERE/'selected_parameters.json')
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}
def worker(mode,seed,fold,out,cfg,selected=None):
    ck=out/'checkpoints'/f'{fold["name"]}_seed{seed}'
    if ck.exists():raise FileExistsError(ck)
    ck.mkdir(parents=True)
    mc=cfg['market']
    data=v9.tetouan_data(ROOT/'v9/external_data/tetouan_power_consumption.csv',fold['zone'],mc) if mode=='development' else v10.household_data(ROOT/'v10/market/external_data/household_10min.csv',fold,mc)
    start=time.perf_counter();bank=v9.fit_bank(data,mc,seed,cfg['offset']);bankseconds=time.perf_counter()-start
    methods,b,y,state,meta,gates,models=study(data,mc,seed,cfg['offset'],bank)
    if selected:
        methods['selected_policy']=methods['residual_'+selected]
        methods['direct_matched_policy']=methods['direct_'+selected]
    # All scientific decisions complete before any test metric is read.
    joblib.dump(models,ck/'models.joblib',compress=3)
    (ck/'model_lock.json').write_text(json.dumps(dict(model_sha256=sha(ck/'models.joblib'),selected_strategy=selected,source_hashes=hashes(),test_labels_for_tuning=0),indent=2)+'\n')
    rows=[];states=[];saved={};te=b['test'];w=np.asarray(mc['path_probabilities'])[:,None]
    for name,pred in methods.items():
        key=dict(seed=seed,fold=fold['name'],method=name)
        rows.append(key|dict(primary_loss=weighted_risk(pred,y,te,mc['path_probabilities']),test_origins=len(te)))
        loss=abs(pred[:,te]-y[te])
        for s in range(3):
            mask=state[:,te]==s;mass=float(np.sum(w*mask));total=float(np.sum(w*mask*loss))
            states.append(key|dict(state=s,state_name=v9.STATE_NAMES[s],conditional_loss=total/mass,total_loss_contribution=total/len(te),weighted_origin_mass=mass))
        saved[name]=pred[:,te]
    for name,values in [('per_seed.csv',rows),('state_per_seed.csv',states),('gates.csv',[dict(seed=seed,fold=fold['name'],**r) for r in gates])]:pd.DataFrame(values).to_csv(ck/name,index=False)
    dm=dict(data['metadata']);dm['inherited_primary_metric_text']=dm['primary_metric'];dm['primary_metric']='native_MAE_kW'
    (ck/'metadata.json').write_text(json.dumps(dict(method=meta,data=dm,bank_seconds=bankseconds,total_seconds=time.perf_counter()-start),indent=2)+'\n')
    np.savez_compressed(ck/'predictions.npz',y=y[te],state=state[:,te],origins=data['origins'][te],weights=w[:,0],**saved)
    return dict(seed=seed,fold=fold['name'],seconds=time.perf_counter()-start)
def summarize(out,cfg,mode):
    for fn in ('per_seed.csv','state_per_seed.csv','gates.csv'):
        pd.concat([pd.read_csv(p) for p in sorted((out/'checkpoints').glob('*/'+fn))],ignore_index=True).to_csv(out/fn,index=False)
    d=pd.read_csv(out/'per_seed.csv');p=d.pivot(index=['seed','fold'],columns='method',values='primary_loss')
    st=pd.read_csv(out/'state_per_seed.csv').pivot(index=['seed','fold','state'],columns='method',values='conditional_loss')
    if mode=='development':
        scores=[]
        for strategy in STRATEGIES:
            name='residual_'+strategy;r=p[name]/p.legacy_full;s=st[name]/st.legacy_full
            maxfold=float(r.groupby('fold').mean().max());maxstate=float(s.groupby(['fold','state']).mean().max())
            violation=max(0.,maxfold-1.01,maxstate-1.02)
            scores.append(dict(strategy=strategy,mean_ratio=float(r.mean()),max_fold_ratio=maxfold,max_fold_state_ratio=maxstate,guard_violation=violation))
        # A fixed hierarchy emphasizes prior observed cross-zone fragility.
        best=min(scores,key=lambda r:(r['guard_violation'],r['mean_ratio'],STRATEGIES.index(r['strategy'])))
        payload=dict(selected_strategy=best['strategy'],development_scores=scores,rule=cfg['selection'],development_per_seed_sha256=sha(out/'per_seed.csv'),selected_before_final=True)
        (HERE/'selected_parameters.json').write_text(json.dumps(payload,indent=2)+'\n');print(json.dumps(payload),flush=True)
    elif mode=='final':
        rows=[]
        for a,b in cfg['primary_pairs']:
            aa=d[d.method==a].groupby('seed').primary_loss.mean();bb=d[d.method==b].groupby('seed').primary_loss.mean()
            rows.append(contrast(aa,bb,a,b,'reused_fixed_household','market_v12_5',len(cfg['primary_pairs']),fraction=.005))
        primary=holm(rows);primary.to_csv(out/'primary_comparisons.csv',index=False)
        fold=(p.selected_policy/p.legacy_full-1).groupby('fold').mean();state=(st.selected_policy/st.legacy_full-1).groupby(['fold','state']).mean()
        main=primary[(primary.candidate=='selected_policy')&primary.reference.isin(['legacy_full','v11_input'])]
        decision=dict(promote=bool((main.practical_confirmed&(main.p_t_holm<.05)).all() and fold.max()<=.01 and state.max()<=.02),
            reference_policy='frozen_v11_input',legacy_full_retained=True,max_fold_relative_harm=float(fold.max()),max_fold_state_relative_harm=float(state.max()),
            scope='computational seeds on reused single-household series',reused_target_series=True,production_deployment=False,postfinal_tuning=False)
        (out/'decision.json').write_text(json.dumps(decision,indent=2)+'\n');print(json.dumps(decision),flush=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['development','final','reproduce'],required=True);ap.add_argument('--out');a=ap.parse_args()
    cfg=json.loads((HERE/'protocol.json').read_text());out=Path(a.out) if a.out else HERE/('results' if a.mode=='final' else a.mode)
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True);(out/'checkpoints').mkdir()
    lock=hashes();(out/'execution_lock.json').write_text(json.dumps(lock,indent=2)+'\n')
    if a.mode=='development':seeds=cfg['development_seeds'];folds=[dict(name=f'tetouan_zone{i}',zone=i) for i in (1,2,3)];selected=None
    else:
        assert lock==json.loads((HERE/'protocol_lock.json').read_text()),'source lock mismatch'
        seeds=cfg['final_seeds'][:1] if a.mode=='reproduce' else cfg['final_seeds'];folds=cfg['folds'];selected=json.loads((HERE/'selected_parameters.json').read_text())['selected_strategy']
    progress=[]
    for seed in seeds:
        for fold in folds:
            result=worker('development' if a.mode=='development' else 'final',seed,fold,out,cfg,selected)
            progress.append(result);(out/'PROGRESS.json').write_text(json.dumps(progress,indent=2)+'\n');print(json.dumps(result),flush=True)
    assert hashes()==lock,'source changed during run'
    summarize(out,cfg,a.mode)
if __name__=='__main__':main()
