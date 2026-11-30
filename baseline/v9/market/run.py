from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import sys
sys.dont_write_bytecode=True
import argparse,json,hashlib,time,platform,traceback,copy
from datetime import datetime,timezone
from pathlib import Path
import numpy as np,pandas as pd,scipy
from methods import HERE,LAB,old,tetouan_data,study_dataset
from analysis import summarize


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def default(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,Path):return str(x)
    raise TypeError(type(x).__name__)
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=default,allow_nan=False)+'\n')
def sources():
    paths=[HERE/n for n in ['methods.py','run.py','analysis.py','test_methods.py','protocol.json']]
    paths += [p for p in LAB.rglob('*.py') if not p.is_relative_to(LAB/'v9')]
    paths += [LAB/'data/appliances_energy.csv',LAB/'v9/external_data/tetouan_power_consumption.csv',LAB/'v9/external_data/SOURCE.json']
    return {str(p.relative_to(LAB)):sha(p) for p in sorted(paths)}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path);ap.add_argument('--debug',action='store_true');ap.add_argument('--lock',action='store_true')
    args=ap.parse_args();c=json.loads((HERE/'protocol.json').read_text())
    if args.lock:
        assert not (HERE/'PROTOCOL_LOCK.json').exists()
        dump(HERE/'PROTOCOL_LOCK.json',dict(frozen_utc=datetime.now(timezone.utc).isoformat(),sha256=sources()));print('protocol locked');return
    out=args.output.resolve();assert out.is_relative_to(HERE) and not out.exists()
    if not args.debug:assert sources()==json.loads((HERE/'PROTOCOL_LOCK.json').read_text())['sha256']
    out.mkdir(parents=True);cfg=copy.deepcopy(c['market']);seeds=c['debug_seeds'] if args.debug else c['final_seeds']
    if args.debug:cfg.update(warmup_checkpoints=[40,80],candidate_steps=10,synthetic_rows=1800)
    dump(out/'RUN_START.json',dict(started_utc=datetime.now(timezone.utc).isoformat(),debug=args.debug,seeds=seeds,
        source_sha256=sources(),python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,threads=1))
    results={};timings=[];t0=time.perf_counter()
    try:
        fixed={'uci_appliances':old.empirical_market(LAB/'data/appliances_energy.csv',cfg)}
        for zone in [1,2,3]:fixed['tetouan_'+str(zone)]=tetouan_data(LAB/'v9/external_data/tetouan_power_consumption.csv',zone,cfg)
        for dataset,zone in [('synthetic',0),('uci_appliances',0),('tetouan',1),('tetouan',2),('tetouan',3)]:
          offset=c['offsets']['market']+(zone*1000000 if dataset=='tetouan' else 0)
          for seed in seeds:
            ts=time.perf_counter()
            data=old.synthetic_market(offset+seed,cfg) if dataset=='synthetic' else fixed['tetouan_'+str(zone) if dataset=='tetouan' else dataset]
            part=study_dataset(data,cfg,seed,offset,dataset,zone)
            for k,v in part.items():results.setdefault(k,[]).extend(v)
            timings.append(dict(dataset=dataset,zone=zone,seed=seed,seconds=time.perf_counter()-ts))
            # Per-run checkpoints retain completed work without changing results.
            ck=out/'checkpoints'/f'{dataset}_zone{zone}_seed{seed}';ck.mkdir(parents=True)
            for k,v in part.items():
                if k=='decisions':dump(ck/(k+'.json'),v)
                else:pd.DataFrame(v).to_csv(ck/(k+'.csv'),index=False,float_format='%.17g')
            dump(out/'PROGRESS.json',dict(completed=timings,counts={k:len(v) for k,v in results.items()}))
            print(f'market v9 {dataset} zone={zone} seed={seed} seconds={timings[-1]["seconds"]:.3f}',flush=True)
        for k,v in results.items():
            if k=='decisions':dump(out/'decisions.json',v)
            else:pd.DataFrame(v).to_csv(out/(k+'.csv'),index=False,float_format='%.17g')
        macro,pairs=summarize(out)
        assert len(results['rows'])==len(seeds)*9*8
        assert len(macro)==len(seeds)*5*8
        dump(out/'SUMMARY.json',dict(completed=True,n_seeds=len(seeds),raw_rows=len(results['rows']),macro_rows=len(macro),
            primary_comparisons=sum(bool(x['family']) for x in pairs),dataset_bank_fits=len(timings),
            tetouan_zones_averaged_within_seed=True,uci_reuses_old_holdout=True,tetouan_external_to_v8=True,
            final_seed_tuning=False,source_hashes_verified=True,
            csv_sha256={p.name:sha(p) for p in sorted(out.glob('*.csv'))}))
        dump(out/'TIMING.json',dict(total_seconds=time.perf_counter()-t0,per_bank=timings))
    except BaseException:
        dump(out/'FAILURE.json',dict(traceback=traceback.format_exc()));raise


if __name__=='__main__':main()
