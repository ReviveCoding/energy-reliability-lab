"""Run registered development/selection and locked single-use final studies."""
from __future__ import annotations
import os
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_k]='1'
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import argparse, hashlib, json, time, platform, importlib.metadata, datetime, subprocess
import numpy as np
import pandas as pd
from methods import ROOT, v12, VARIANTS, delayed_hedge
HERE=Path(__file__).resolve().parent
ART=ROOT/'artifacts/v14/market'
REG=json.loads((ROOT/'config/v14_seed_registry.json').read_text())['marketforge_qtr_energy']

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def sources():
    paths=list(HERE.glob('*.py'))+[HERE/'protocol.json',HERE/'external_contract.json',HERE/'external_eligibility.json']
    if (HERE/'selected_parameters.json').exists():paths.append(HERE/'selected_parameters.json')
    paths += [ROOT/'config/frozen_files.json', ROOT/'config/v14_seed_registry.json',
              ROOT/'plans/v14-market-residual-hedge.md',HERE/'README.md']
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(paths)}
def environment():
    return dict(python=platform.python_version(),platform=platform.platform(),
                dependencies={p:importlib.metadata.version(p) for p in ['numpy','scipy','pandas','scikit-learn','joblib','threadpoolctl']})

def baseline_cache(seed,zone,phase,external_source=None):
    cfg=json.loads((ROOT/'baseline/v12/market/protocol.json').read_text())
    mc=dict(cfg['market']);proto=json.loads((HERE/'protocol.json').read_text())
    domain=f'tetouan_zone{zone}' if external_source is None else str(zone)
    source_path=ROOT/'baseline/v9/external_data/tetouan_power_consumption.csv' if external_source is None else Path(external_source)
    if external_source is not None:mc.update(horizon_steps=1,outage_period_steps=48,outage_start=8,outage_end=24)
    cache=ART/'baseline_cache'/f'{domain}_seed{seed}'
    cache.mkdir(parents=True,exist_ok=True)
    payload=cache/'forecasts.npz'; receipt=cache/'receipt.json'
    expected=dict(seed=seed,zone=zone,source_data_sha256=sha(source_path),
                  baseline_manifest_sha256=sha(ROOT/'config/frozen_files.json'),
                  market_configuration=mc,upstream_offset=proto['upstream_offset'])
    if external_source is not None:
        expected['adapter_sha256']=sha(HERE/'external_adapter.py')
        expected['adapter_contract_sha256']=sha(HERE/'external_contract.json')
    if payload.exists() and receipt.exists():
        r=json.loads(receipt.read_text())
        if r['inputs']!=expected or r['forecasts_sha256']!=sha(payload):raise ValueError('baseline cache mismatch')
        return dict(np.load(payload)),r
    start=time.perf_counter()
    if external_source is None:
        data=v12.v9.tetouan_data(source_path,zone,mc)
    else:
        from external_adapter import data_for_site
        data=data_for_site(source_path,zone,mc)
    bank=v12.v9.fit_bank(data,mc,seed,proto['upstream_offset'])
    bank_seconds=time.perf_counter()-start
    preds,bank,y,state,meta,gates,models=v12.study(data,mc,seed,proto['upstream_offset'],bank)
    matched=meta['matched_information']
    for key in ('feature_sha256','fit_index_sha256','sample_weight_sha256','rows','origins','features','parameters'):
        assert matched['residual'][key]==matched['direct'][key],key
    gate=v12.old.split_stage(data,bank,mc)['final_gate']
    take=np.concatenate([gate,bank['test']]);ng=len(gate)
    saved={k:arr[:,take] for k,arr in preds.items()}
    saved.update(y=y[take],state=state[:,take],origins=data['origins'][take],
                 gate_index=np.arange(ng),test_index=np.arange(ng,len(take)),horizon_steps=np.array(mc['horizon_steps']))
    np.savez_compressed(payload,**saved)
    r=dict(inputs=expected,phase_created=phase,forecasts_sha256=sha(payload),baseline_fit_seconds=time.perf_counter()-start,
           upstream_bank_seconds=bank_seconds,metadata=meta,
           data_metadata=data['metadata'],model_parameters=matched,
           test_labels_for_training=0,original_target_units='Tetouan source power units, unspecified physical scale' if external_source is None else 'kWh per next hour')
    dump(receipt,r)
    return saved,r


def evaluate_case(seed,zone,phase,external_source=None):
    domain=f'tetouan_zone{zone}' if external_source is None else str(zone)
    out=ART/phase/f'{domain}_seed{seed}'
    out.mkdir(parents=True,exist_ok=True)
    data,receipt=baseline_cache(seed,zone,phase,external_source)
    proto=json.loads((HERE/'protocol.json').read_text());wp=np.asarray(proto['path_probabilities'])[:,None]
    te=data['test_index'];y=data['y'];st=data['state'];target=y[te]
    predictions={k:data[k][:,te] for k in ('legacy_full','legacy_early','v11_input','v11_endpoint','residual_endpoint',
                                         'direct_endpoint','residual_global','residual_recent_guard')}
    diagnostics=[];weightlogs=[];events=[];event_arrays={}
    for variant in VARIANTS:
        start=time.perf_counter()
        p,logs,ev,diag=delayed_hedge(data,y,st,data['origins'],te,data['gate_index'],wp[:,0],int(data['horizon_steps']),variant,
                                    prior=proto['prior'],anchor_floor=proto['anchor_floor'],bias_window=proto['recent_bias_window'])
        predictions[variant['name']]=p
        diagnostics.append(dict(seed=seed,domain=domain,variant=variant['name'],
                                candidate_seconds=time.perf_counter()-start,baseline_fit_seconds=receipt['baseline_fit_seconds'],**diag))
        weightlogs.extend(dict(variant=variant['name'],**r) for r in logs)
        # Identical release clocks are retained once per variant for independent timing checks.
        events.append(dict(variant=variant['name'],updates=len(ev),minimum_delay=int((ev[:,3]-ev[:,1]).min()) if len(ev) else None))
        event_arrays[variant['name']]=ev
    if phase=='final':
        chosen=json.loads((HERE/'selected_parameters.json').read_text())['selected_candidate']
        predictions['selected_policy']=predictions[chosen]
    rows=[];states=[];trans=[]
    for name,p in predictions.items():
        loss=abs(p-target)
        rows.append(dict(seed=seed,domain=domain,method=name,primary_loss=float((wp*loss).sum()/len(te)),test_origins=len(te),unit='source_power_units_unspecified' if external_source is None else 'kWh'))
        for s in range(3):
            mask=st[:,te]==s;mass=float((wp*mask).sum())
            states.append(dict(seed=seed,domain=domain,state=s,method=name,
                               conditional_loss=float((wp*mask*loss).sum()/mass),weighted_origin_mass=mass))
        # Transition errors are observed outcomes, used only for evaluation.
        baseline_loss=abs(predictions['v11_input']-target)
        for pth in range(4):
            switches=np.flatnonzero(np.r_[False,np.diff(st[pth,te])!=0])
            for j in switches:
                stop=min(j+48,len(te));delta=loss[pth,j:stop]-baseline_loss[pth,j:stop]
                cumulative=np.cumsum(delta)/np.arange(1,len(delta)+1)
                hit=np.flatnonzero(cumulative<=0)
                trans.append(dict(seed=seed,domain=domain,method=name,path=pth,position=int(j),
                                  from_state=int(st[pth,te[j-1]]),to_state=int(st[pth,te[j]]),
                                  recovery_origins=int(hit[0]+1) if len(hit) else None,
                                  window=len(delta),post_transition_mean_difference=float(delta.mean())))
    for fn,records in [('per_seed.csv',rows),('state_per_seed.csv',states),('weights.csv',weightlogs),('transitions.csv',trans)]:
        pd.DataFrame(records).to_csv(out/fn,index=False)
    np.savez_compressed(out/'predictions.npz',target=target,state=st[:,te],origins=data['origins'][te],weights=wp[:,0],**predictions)
    np.savez_compressed(out/'maturity_events.npz',horizon_steps=data['horizon_steps'],**event_arrays)
    dump(out/'diagnostics.json',dict(methods=diagnostics,timing_events=events,baseline_receipt=receipt))
    artifacts={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!='case_complete.json'}
    dump(out/'case_complete.json',dict(seed=seed,domain=domain,phase=phase,source_hashes=sources(),artifact_sha256=artifacts))
    return dict(seed=seed,zone=zone,phase=phase,baseline_seconds=receipt['baseline_fit_seconds'],
                candidate_seconds=sum(r['candidate_seconds'] for r in diagnostics))


def summarize(phase):
    out=ART/phase
    for name in ('per_seed.csv','state_per_seed.csv','transitions.csv'):
        parts=sorted(out.glob('*_seed*/'+name))
        pd.concat([pd.read_csv(p) for p in parts],ignore_index=True).to_csv(out/name,index=False)
    d=pd.read_csv(out/'per_seed.csv');s=pd.read_csv(out/'state_per_seed.csv')
    p=d.pivot(index=['seed','domain'],columns='method',values='primary_loss')
    q=s.pivot(index=['seed','domain','state'],columns='method',values='conditional_loss')
    candidates=[]
    for ix,v in enumerate(VARIANTS):
        name=v['name'];ratio=p[name]/p.v11_input;sr=q[name]/q.v11_input
        maximum=max(float(ratio.groupby('domain').mean().max()),float(sr.groupby(['domain','state']).mean().max()))
        candidates.append(dict(candidate=name,order=ix,guard_violation=max(0.,maximum-1.01),
                               mean_ratio=float(ratio.mean()),max_domain_state_ratio=maximum))
    chosen=min(candidates,key=lambda r:(r['guard_violation'],r['mean_ratio'],r['order']))
    result=dict(phase=phase,seeds=sorted(d.seed.unique().tolist()),domain_count=3,
                selected_candidate=chosen['candidate'],candidates=candidates,
                external_evidence=False,independent_unit='computational seed conditional on existing three Tetouan zones',
                data_peeking=False,per_seed_sha256=sha(out/'per_seed.csv'))
    dump(out/'selection.json',result)
    if phase=='selection':dump(HERE/'selected_parameters.json',result)
    print(json.dumps(result),flush=True)


def seal():
    selected=HERE/'selected_parameters.json'
    if not selected.exists():raise RuntimeError('selection is incomplete')
    chosen=json.loads(selected.read_text())
    if chosen['seeds']!=sorted(REG['selection']):raise RuntimeError('not all registered selection seeds completed')
    eligibility=json.loads((HERE/'external_eligibility.json').read_text())
    if len(eligibility['selected_sites'])<2:raise RuntimeError('independent external evidence not eligible')
    payload=dict(locked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),source_hashes=sources(),
                 environment=environment(),selected_candidate=chosen['selected_candidate'],
                 final_seeds=REG['final'],external=eligibility,
                 gate_status='ready_for_parent_review; final values unscored',
                 git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    with (HERE/'pre_final_lock.json').open('x') as f:json.dump(payload,f,indent=2)
    print(json.dumps(payload),flush=True)


def final_summary():
    out=ART/'final'
    for name in ('per_seed.csv','state_per_seed.csv','transitions.csv'):
        pd.concat([pd.read_csv(p) for p in sorted(out.glob('*_seed*/'+name))],ignore_index=True).to_csv(out/name,index=False)
    dump(out/'completion.json',dict(completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        source_hashes=sources(),seeds=REG['final'],
        selected_candidate=json.loads((HERE/'selected_parameters.json').read_text())['selected_candidate'],
        protocol_lock_sha256=sha(HERE/'pre_final_lock.json'),
        cases=len(list(out.glob('*_seed*/per_seed.csv'))),
        final_targets_used_for_selection=False,original_v13_replay=False))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['development','selection','final'])
    ap.add_argument('--one',action='store_true');ap.add_argument('--resume',action='store_true')
    ap.add_argument('--seal',action='store_true');ap.add_argument('--confirm-locked-final',action='store_true')
    ap.add_argument('--external-source',type=Path,default=ROOT.parent/'external_opsd/household_data_60min_singleindex.csv')
    a=ap.parse_args()
    if a.seal:seal();return
    if a.phase is None:ap.error('--phase or --seal required')
    if a.phase=='final':
        if a.one:raise RuntimeError('final sample size cannot be reduced')
        if not a.confirm_locked_final:raise RuntimeError('final seeds are sealed pending parent review')
        lockpath=HERE/'pre_final_lock.json'
        if not lockpath.exists():raise RuntimeError('pre-final lock missing')
        prereg=json.loads(lockpath.read_text())
        if prereg['source_hashes']!=sources():raise RuntimeError('pre-final scientific source hash mismatch')
        if prereg['environment']['dependencies']!=environment()['dependencies']:raise RuntimeError('dependency mismatch')
        if prereg['environment']['python']!=environment()['python']:raise RuntimeError('Python version mismatch')
        if prereg['final_seeds']!=REG['final']:raise RuntimeError('final seed mismatch')
        from verify import baseline_preserved
        baseline_preserved()
        from external_adapter import CONTRACT
        if sha(a.external_source)!=CONTRACT['csv_sha256']:raise RuntimeError('external data digest mismatch')
        out=ART/'final';out.mkdir(parents=True,exist_ok=True)
        if (out/'completion.json').exists():raise RuntimeError('registered final evaluation is already complete; rerun refused')
        receipt=out/'final_run_started.json'
        if not a.resume:
            with receipt.open('x') as f:json.dump(dict(started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    protocol_lock_sha256=sha(lockpath),single_registered_evaluation=True),f,indent=2)
        elif not receipt.exists() or json.loads(receipt.read_text())['protocol_lock_sha256']!=sha(lockpath):
            raise RuntimeError('cannot resume a different or nonexistent final execution')
        seeds=REG['final'];zones=prereg['external']['selected_sites'];external=a.external_source
    else:
        out=ART/a.phase;out.mkdir(parents=True,exist_ok=True)
        seeds=REG[a.phase][:1] if a.one else REG[a.phase]
        zones=[1] if a.one else [1,2,3];external=None
    lock=sources()
    execution_path=out/'execution_lock.json'
    if execution_path.exists():
        old=json.loads(execution_path.read_text())
        if a.phase=='final' and old['source_hashes']!=lock:raise RuntimeError('final source changed')
        if old['source_hashes']!=lock:dump(out/('prior_execution_lock_'+hashlib.sha256(json.dumps(old,sort_keys=True).encode()).hexdigest()[:12]+'.json'),old)
    dump(execution_path,dict(source_hashes=lock,environment=environment(),phase=a.phase))
    for seed in seeds:
        for zone in zones:
            domain=f'tetouan_zone{zone}' if external is None else str(zone)
            ck=out/f'{domain}_seed{seed}'
            if a.resume and (ck/'case_complete.json').exists():
                completed=json.loads((ck/'case_complete.json').read_text())
                if completed['source_hashes']!=lock:raise RuntimeError('completed case scientific source mismatch')
                if any(sha(ck/name)!=digest for name,digest in completed['artifact_sha256'].items()):
                    raise RuntimeError('completed case artifact digest mismatch')
                continue
            if ck.exists() and (ck/'per_seed.csv').exists():raise FileExistsError(ck)
            print(json.dumps(evaluate_case(seed,zone,a.phase,external)),flush=True)
    if sources()!=lock:raise RuntimeError('scientific sources changed during execution')
    if a.phase=='final':final_summary()
    elif not a.one:summarize(a.phase)
if __name__=='__main__':main()
