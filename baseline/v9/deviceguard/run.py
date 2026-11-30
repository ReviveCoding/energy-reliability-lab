from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import sys
sys.dont_write_bytecode=True
import argparse,json,hashlib,time,traceback,platform
from pathlib import Path
from datetime import datetime,timezone
import numpy as np,pandas as pd,scipy
from methods import HERE,LAB,study_seed,ARMS
from analysis import summarize


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def sources():
    p=[HERE/name for name in ['methods.py','analysis.py','run.py','test_methods.py','protocol.json']]
    p += [x for x in LAB.rglob('*.py') if not x.is_relative_to(LAB/'v9')]
    return {str(x.relative_to(LAB)):sha(x) for x in sorted(p)}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path);ap.add_argument('--debug',action='store_true');ap.add_argument('--lock',action='store_true')
    args=ap.parse_args();c=json.loads((HERE/'protocol.json').read_text())
    if args.lock:
        assert not (HERE/'PROTOCOL_LOCK.json').exists()
        dump(HERE/'PROTOCOL_LOCK.json',dict(frozen_utc=datetime.now(timezone.utc).isoformat(),sha256=sources()))
        print('protocol locked');return
    out=args.output.resolve();assert out.is_relative_to(HERE) and not out.exists()
    if not args.debug:assert json.loads((HERE/'PROTOCOL_LOCK.json').read_text())['sha256']==sources()
    out.mkdir(parents=True);t0=time.perf_counter();seeds=c['debug_seeds'] if args.debug else c['final_seeds']
    dump(out/'RUN_START.json',dict(started_utc=datetime.now(timezone.utc).isoformat(),seeds=seeds,debug=args.debug,
        source_sha256=sources(),python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,threads=1))
    results={};timings=[]
    try:
        for seed in seeds:
            ts=time.perf_counter();result=study_seed(seed,c)
            for k,rows in result.items():results.setdefault(k,[]).extend(rows)
            timings.append(dict(seed=seed,seconds=time.perf_counter()-ts))
            dump(out/'PROGRESS.json',dict(completed_seeds=[x['seed'] for x in timings],rows={k:len(v) for k,v in results.items()}))
            print(f'device v9 seed={seed} seconds={timings[-1]["seconds"]:.3f}',flush=True)
        for k,rows in results.items():pd.DataFrame(rows).to_csv(out/(k+'.csv'),index=False,float_format='%.17g')
        frame,pairs=summarize(out,c)
        assert len(frame)==len(seeds)*12*4*len(ARMS)
        assert (frame.total_actual_cost<=frame.common_cap+1e-9).all()
        assert not frame.late_purchases.any()
        dump(out/'SUMMARY.json',dict(completed=True,n_seeds=len(seeds),rows={k:len(v) for k,v in results.items()},
            primary_comparisons=sum(bool(r['family']) for r in pairs),all_caps_satisfied=True,no_late_purchases=True,
            final_seed_tuning=False,source_hashes_verified=True,
            csv_sha256={p.name:sha(p) for p in sorted(out.glob('*.csv'))}))
        dump(out/'TIMING.json',dict(total_seconds=time.perf_counter()-t0,per_seed=timings))
    except BaseException:
        dump(out/'FAILURE.json',dict(traceback=traceback.format_exc()));raise


if __name__=='__main__':main()
