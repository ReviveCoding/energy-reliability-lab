import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import sys
sys.dont_write_bytecode=True
import argparse,json,hashlib,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd,joblib
from methods import ROOT,v9,v10,study,weighted_risk
sys.path.insert(0,str(ROOT/'v11/integration'))
from stats import contrast,holm
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def hashes():
    paths=list(HERE.glob('*.py'))+[HERE/'protocol.json',ROOT/'v11/integration/stats.py']
    if (HERE/'selected_parameters.json').exists():paths.append(HERE/'selected_parameters.json')
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}
def worker(args):
    mode,seed,fold,variant_names,outstr=args;out=Path(outstr);cfg=json.loads((HERE/'protocol.json').read_text());mc=cfg['market']
    tag=f'{fold["name"]}_seed{seed}';ck=out/'checkpoints'/tag
    if ck.exists():raise FileExistsError(ck)
    ck.mkdir(parents=True)
    if mode=='development':data=v9.tetouan_data(ROOT/'v9/external_data/tetouan_power_consumption.csv',fold['zone'],mc)
    else:data=v10.household_data(ROOT/'v10/market/external_data/household_10min.csv',fold,mc)
    start=time.perf_counter();bank=v9.fit_bank(data,mc,seed,cfg['offset']);bankseconds=time.perf_counter()-start
    rows=[];states=[];gates=[];metadata={};predsave={};models={}
    for name in variant_names:
        methods,b,y,state,meta,gl,mdl=study(data,mc,seed,cfg['offset'],cfg['variants'][name],bank)
        meta['bank_seconds']=bankseconds;metadata[name]=meta;models[name]=mdl
        for method,pred in methods.items():
            key=dict(seed=seed,fold=fold['name'],variant=name,method=method)
            rows.append(key|dict(primary_loss=weighted_risk(pred,y,b['test'],mc['path_probabilities']),test_origins=len(b['test'])))
            te=b['test'];w=np.asarray(mc['path_probabilities'])[:,None];loss=abs(pred[:,te]-y[te])
            for s in range(3):
                mask=state[:,te]==s;mass=float(np.sum(w*mask));total=float(np.sum(w*mask*loss))
                states.append(key|dict(state=s,conditional_loss=total/mass,total_loss_contribution=total/len(te),weighted_origin_mass=mass))
            predsave[name+'__'+method]=pred[:,te]
        gates.extend(dict(seed=seed,fold=fold['name'],variant=name,**r) for r in gl)
    for filename,values in [('per_seed.csv',rows),('state_per_seed.csv',states),('gates.csv',gates)]:pd.DataFrame(values).to_csv(ck/filename,index=False)
    (ck/'metadata.json').write_text(json.dumps(dict(metadata=metadata,data=data['metadata'],seconds=time.perf_counter()-start),indent=2)+'\n')
    te=bank['test'];np.savez_compressed(ck/'predictions.npz',y=y[te],state=state[:,te],origins=data['origins'][te],weights=np.asarray(mc['path_probabilities']),**predsave)
    joblib.dump(models,ck/'new_models.joblib',compress=3)
    return dict(seed=seed,fold=fold['name'],seconds=time.perf_counter()-start)
def summarize(out,cfg,mode):
    for fn in ['per_seed.csv','state_per_seed.csv','gates.csv']:
        pd.concat([pd.read_csv(p) for p in sorted((out/'checkpoints').glob('*/'+fn))],ignore_index=True).to_csv(out/fn,index=False)
    d=pd.read_csv(out/'per_seed.csv')
    if mode=='development':
        scores=[]
        for name,g in d.groupby('variant'):
            p=g.pivot(index=['seed','fold'],columns='method',values='primary_loss')
            scores.append(dict(variant=name,mean_ratio=float((p.residual_input/p.legacy_full).mean()),max_fold_ratio=float((p.residual_input/p.legacy_full).groupby('fold').mean().max())))
        chosen=min(scores,key=lambda r:(r['mean_ratio'],cfg['variants'][r['variant']]['leaves'],cfg['variants'][r['variant']]['weekly']))
        payload=dict(selected_variant=chosen['variant'],development_scores=scores,selection_uses_only_tetouan=True,
            development_results_sha256=sha(out/'per_seed.csv'),rule='minimum equal seed/zone input-router MAE ratio versus unchanged full legacy; tie prefers fewer leaves then no weekly features')
        (HERE/'selected_parameters.json').write_text(json.dumps(payload,indent=2)+'\n');print(json.dumps(payload),flush=True)
    else:
        pairs=cfg['primary_pairs'];rows=[]
        for a,b in pairs:
            aa=d[d.method==a].groupby('seed').primary_loss.mean();bb=d[d.method==b].groupby('seed').primary_loss.mean()
            rows.append(contrast(aa,bb,a,b,'external_fixed_household','market_'+str(len(pairs)),len(pairs)))
        primary=holm(rows);primary.to_csv(out/'primary_comparisons.csv',index=False)
        p=d.pivot(index=['seed','fold'],columns='method',values='primary_loss')
        foldrat=((p.residual_input-p.legacy_full)/p.legacy_full).groupby('fold').mean()
        st=pd.read_csv(out/'state_per_seed.csv').pivot(index=['seed','fold','state'],columns='method',values='conditional_loss')
        stratio=((st.residual_input-st.legacy_full)/st.legacy_full).groupby(['fold','state']).mean()
        main=primary[(primary.candidate=='residual_input')&(primary.reference=='legacy_full')].iloc[0]
        decision=dict(promote=bool(main.practical_confirmed and main.p_t_holm<.05 and foldrat.max()<=.01 and stratio.max()<=.02),
          max_fold_relative_harm=float(foldrat.max()),max_fold_state_relative_harm=float(stratio.max()),
          fixed_candidate='residual_input',reference='legacy_full',independent_unit='computational seed conditional on reused one-household series',
          reused_target_series=True,production_deployment=False,source_locked=True)
        (out/'decision.json').write_text(json.dumps(decision,indent=2)+'\n');print(json.dumps(decision),flush=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['development','final','reproduce'],required=True);ap.add_argument('--workers',type=int,default=2);ap.add_argument('--out');a=ap.parse_args()
    cfg=json.loads((HERE/'protocol.json').read_text());out=Path(a.out) if a.out else HERE/('results' if a.mode=='final' else a.mode)
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True);(out/'checkpoints').mkdir();lock=hashes();(out/'execution_lock.json').write_text(json.dumps(lock,indent=2)+'\n')
    mode='development' if a.mode=='development' else 'final'
    if mode=='development':seeds=cfg['development_seeds'];folds=[dict(name='tetouan_zone'+str(i),zone=i) for i in [1,2,3]];variants=list(cfg['variants'])
    else:
        if hashes()!=json.loads((HERE/'protocol_lock.json').read_text()):raise ValueError('source lock mismatch')
        seeds=cfg['final_seeds'][:1] if a.mode=='reproduce' else cfg['final_seeds'];folds=cfg['folds'];variants=[json.loads((HERE/'selected_parameters.json').read_text())['selected_variant']]
    jobs=[(mode,s,f,variants,str(out)) for s in seeds for f in folds];progress=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for result in pool.map(worker,jobs):
            progress.append(result);(out/'PROGRESS.json').write_text(json.dumps(progress,indent=2)+'\n');print(json.dumps(result),flush=True)
    assert lock==hashes(),'sources changed during execution'
    if a.mode!='reproduce':summarize(out,cfg,mode)
    else:
        for fn in ['per_seed.csv','state_per_seed.csv','gates.csv']:pd.concat([pd.read_csv(p) for p in sorted((out/'checkpoints').glob('*/'+fn))]).to_csv(out/fn,index=False)
if __name__=='__main__':main()
