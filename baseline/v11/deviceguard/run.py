from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys
sys.dont_write_bytecode=True
import argparse,json,hashlib,time,traceback,platform
from pathlib import Path
from datetime import datetime,timezone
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
    paths=[HERE/n for n in ['methods.py','analysis.py','run.py','test_methods.py','verify_results.py','select_development.py','select_candidate.py','protocol.json']]
    for i in range(1,11):
        p=LAB/f'v{i}'
        if p.exists():paths.extend(p.rglob('*.py'))
    return {str(p.relative_to(LAB)):sha(p) for p in sorted(paths)}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['debug','development','selection','final','replay'],default='final');ap.add_argument('--output',type=Path);ap.add_argument('--lock',action='store_true');ap.add_argument('--seed',type=int);a=ap.parse_args()
    c=json.loads((HERE/'protocol.json').read_text())
    if a.lock:
        assert not (HERE/'PROTOCOL_LOCK.json').exists();assert c['v11']['selected_candidate'] is not None
        dump(HERE/'PROTOCOL_LOCK.json',dict(frozen_utc=datetime.now(timezone.utc).isoformat(),sha256=sources()));print('locked');return
    out=a.output.resolve();assert out.is_relative_to(HERE) and not out.exists()
    if a.mode in ('final','replay'):assert sources()==json.loads((HERE/'PROTOCOL_LOCK.json').read_text())['sha256']
    seeds=[a.seed] if a.seed is not None else c['final_seeds' if a.mode in ('final','replay') else a.mode+'_seeds']
    out.mkdir(parents=True);dump(out/'RUN_START.json',dict(mode=a.mode,seeds=seeds,source_sha256=sources(),started_utc=datetime.now(timezone.utc).isoformat(),threads=1,python=platform.python_version()))
    result={};times=[];start=time.perf_counter()
    try:
        for seed in seeds:
            st=time.perf_counter();r=study_seed(seed,c)
            ck=out/'checkpoints'/str(seed);ck.mkdir(parents=True)
            for k,v in r.items():
                result.setdefault(k,[]).extend(v);pd.DataFrame(v).to_csv(ck/(k+'.csv'),index=False,float_format='%.17g')
            times.append(dict(seed=seed,seconds=time.perf_counter()-st));dump(out/'PROGRESS.json',dict(completed=times,rows={k:len(v) for k,v in result.items()}))
            print(f'Device v11 {a.mode} seed={seed} seconds={times[-1]["seconds"]:.2f}',flush=True)
        for k,v in result.items():pd.DataFrame(v).to_csv(out/(k+'.csv'),index=False,float_format='%.17g')
        summary=summarize(out,c);dump(out/'TIMING.json',dict(total_seconds=time.perf_counter()-start,per_seed=times))
        dump(out/'COMPLETION.json',dict(completed=True,summary=summary,csv_sha256={p.name:sha(p) for p in sorted(out.glob('*.csv'))}))
    except BaseException:dump(out/'FAILURE.json',dict(traceback=traceback.format_exc()));raise
if __name__=='__main__':main()
