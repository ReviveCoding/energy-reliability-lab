from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys
sys.dont_write_bytecode=True
import argparse,json,hashlib,copy,time,platform,traceback
from datetime import datetime,timezone
from pathlib import Path
import numpy as np,pandas as pd
from methods import HERE,LAB,study_seed
from analysis import summarize
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def default(x):
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,Path):return str(x)
    raise TypeError(type(x).__name__)
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=default,allow_nan=False)+'\n')
def sources():
    paths=[HERE/n for n in ['methods.py','analysis.py','run.py','test_methods.py','verify_results.py','protocol.json']]
    paths += [p for p in LAB.rglob('*.py') if not p.is_relative_to(LAB/'v10')]
    return {str(p.relative_to(LAB)):sha(p) for p in sorted(paths)}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path);ap.add_argument('--mode',choices=['debug','development','final'],default='final');ap.add_argument('--lock',action='store_true');a=ap.parse_args()
    c=json.loads((HERE/'protocol.json').read_text())
    if a.lock:
        assert not (HERE/'PROTOCOL_LOCK.json').exists();dump(HERE/'PROTOCOL_LOCK.json',dict(frozen_utc=datetime.now(timezone.utc).isoformat(),sha256=sources()));print('locked');return
    out=a.output.resolve();assert out.is_relative_to(HERE) and not out.exists()
    if a.mode=='final':assert sources()==json.loads((HERE/'PROTOCOL_LOCK.json').read_text())['sha256']
    seeds=c['final_seeds'] if a.mode=='final' else c['development_seeds'] if a.mode=='development' else c['debug_seeds']
    out.mkdir(parents=True);dump(out/'RUN_START.json',dict(mode=a.mode,seeds=seeds,source_sha256=sources(),started_utc=datetime.now(timezone.utc).isoformat(),threads=1,python=platform.python_version()))
    results={};times=[];start=time.perf_counter()
    try:
        for seed in seeds:
            st=time.perf_counter();r=study_seed(seed,c)
            for k,v in r.items():results.setdefault(k,[]).extend(v)
            ck=out/'checkpoints'/str(seed);ck.mkdir(parents=True)
            for k,v in r.items():pd.DataFrame(v).to_csv(ck/(k+'.csv'),index=False,float_format='%.17g')
            times.append(dict(seed=seed,seconds=time.perf_counter()-st));dump(out/'PROGRESS.json',dict(completed=times,rows={k:len(v) for k,v in results.items()}));print(f'Device v10 {a.mode} seed={seed} seconds={times[-1]["seconds"]:.2f}',flush=True)
        for k,v in results.items():pd.DataFrame(v).to_csv(out/(k+'.csv'),index=False,float_format='%.17g')
        rows,macro=summarize(out)
        assert len(results['per_seed'])==len(seeds)*5*3*4*6
        dump(out/'SUMMARY.json',dict(completed=True,mode=a.mode,n_seeds=len(seeds),rows=len(results['per_seed']),primary_comparisons=sum(bool(r['family']) for r in rows),final_tuning=False,csv_sha256={p.name:sha(p) for p in sorted(out.glob('*.csv'))}))
        dump(out/'TIMING.json',dict(total_seconds=time.perf_counter()-start,per_seed=times))
    except BaseException:dump(out/'FAILURE.json',dict(traceback=traceback.format_exc()));raise
if __name__=='__main__':main()
