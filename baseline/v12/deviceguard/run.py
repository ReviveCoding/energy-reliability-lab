from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys
sys.dont_write_bytecode=True
import argparse,json,hashlib,time,traceback,platform,csv
from pathlib import Path
from datetime import datetime,timezone
import pandas as pd
from methods import HERE,LAB,study_seed
from analysis import summarize,dump,sha

def sources():
    paths=list(HERE.glob('*.py'))+[HERE/'protocol.json',HERE/'PREREGISTERED_PLAN.json']
    paths.extend(p for p in [HERE/'DEVELOPMENT_SELECTION.json',HERE/'CANDIDATE_SELECTION.json'] if p.exists())
    for v in range(2,12):paths.extend((LAB/f'v{v}').rglob('*.py'))
    for name in ('deviceguard','common'):paths.extend((LAB/name).rglob('*.py'))
    paths.append(LAB/'v11/deviceguard/protocol.json')
    return {str(p.relative_to(LAB)):sha(p) for p in sorted(set(paths))}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['debug','development','selection','final','replay'],default='final')
    ap.add_argument('--output',type=Path);ap.add_argument('--lock',action='store_true');ap.add_argument('--seed',type=int)
    args=ap.parse_args();c=json.loads((HERE/'protocol.json').read_text())
    if args.lock:
        assert not (HERE/'PROTOCOL_LOCK.json').exists() and c['v12']['selected_candidate'] is not None
        assert (HERE/'DEVELOPMENT_SELECTION.json').exists() and (HERE/'CANDIDATE_SELECTION.json').exists()
        dump(HERE/'PROTOCOL_LOCK.json',dict(frozen_utc=datetime.now(timezone.utc).isoformat(),sha256=sources(),
            final_seeds_untouched=True,selected_candidate=c['v12']['selected_candidate']))
        print('Protocol and source locked');return
    assert args.output is not None
    out=args.output.resolve();assert out.is_relative_to(HERE) and not out.exists()
    if args.mode in ('final','replay'):assert sources()==json.loads((HERE/'PROTOCOL_LOCK.json').read_text())['sha256']
    if args.seed is not None:
        assert args.mode in ('debug','replay'),'A planned development/selection/final run must include its complete seed list.'
        if args.mode=='replay':assert args.seed in c['final_seeds']
    seeds=[args.seed] if args.seed is not None else c['final_seeds' if args.mode in ('final','replay') else args.mode+'_seeds']
    out.mkdir(parents=True);dump(out/'RUN_START.json',dict(mode=args.mode,seeds=seeds,source_sha256=sources(),
        started_utc=datetime.now(timezone.utc).isoformat(),threads=1,python=platform.python_version()))
    counts={};times=[];start=time.perf_counter();tables=[]
    try:
        for seed in seeds:
            st=time.perf_counter();r=study_seed(seed,c)
            ck=out/'checkpoints'/str(seed);ck.mkdir(parents=True)
            for key,values in r.items():
                counts[key]=counts.get(key,0)+len(values)
                if key not in tables:tables.append(key)
                pd.DataFrame(values).to_csv(ck/(key+'.csv'),index=False,float_format='%.17g')
            times.append(dict(seed=seed,seconds=time.perf_counter()-st))
            dump(out/'PROGRESS.json',dict(completed=times,rows=counts))
            print(f'DeviceGuard-Sense {args.mode} seed={seed} seconds={times[-1]["seconds"]:.2f}',flush=True)
        # Stream textual CSV rows from immutable seed checkpoints. This avoids
        # retaining hundreds of thousands of detailed receipts as Python dicts.
        for key in tables:
            files=[out/'checkpoints'/str(seed)/(key+'.csv') for seed in seeds];columns=[]
            for path in files:
                with path.open(newline='') as handle:
                    for column in next(csv.reader(handle),[]):
                        if column not in columns:columns.append(column)
            with (out/(key+'.csv')).open('w',newline='') as target:
                writer=csv.DictWriter(target,fieldnames=columns,lineterminator='\n');writer.writeheader()
                for path in files:
                    with path.open(newline='') as handle:writer.writerows(csv.DictReader(handle))
        summary=summarize(out,c)
        dump(out/'TIMING.json',dict(total_seconds=time.perf_counter()-start,per_seed=times))
        dump(out/'COMPLETION.json',dict(completed=True,summary=summary,csv_sha256={p.name:sha(p) for p in sorted(out.glob('*.csv'))}))
    except BaseException:
        dump(out/'FAILURE.json',dict(traceback=traceback.format_exc()));raise
if __name__=='__main__':main()
