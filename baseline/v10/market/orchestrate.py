"""Execution-only resume of the locked experiment, or prespecified4bank replay.

Does not alter model, gate, data, seeds, order of final rows, or statistics.
Completed bank CSV bytes are preserved. Each worker is single-threaded BLAS.
"""
from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys
sys.dont_write_bytecode=True
import json,time,argparse,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime,timezone
import pandas as pd
from methods import HERE,household_data,study
from run import dump,sha,sources
from analysis import summarize

RAW=['rows','state_rows','gate_rows','gate_curve','diagnostics','costs']
_data=None;_fold_name=None
def worker(task):
    global _data,_fold_name
    fold,seed,out,config=task;out=Path(out);cfg=config['market'];name=fold['name']
    ck=out/'checkpoints'/f'{name}_zone0_seed{seed}';assert not ck.exists()
    if _fold_name!=name:
        _data=None
        _data=household_data(HERE/'external_data/household_10min.csv',fold,cfg);_fold_name=name
    offset=1000000000+(1 if name=='year2009' else 2)*1000000
    start=time.perf_counter();part=study(_data,cfg,seed,offset,'household_external',name,0)
    ck.mkdir(parents=True)
    for key,rows in part.items():
        if key=='decisions':dump(ck/'decisions.json',rows)
        else:pd.DataFrame(rows).to_csv(ck/(key+'.csv'),index=False,float_format='%.17g')
    return dict(fold=name,seed=seed,seconds=time.perf_counter()-start,checkpoint=str(ck),worker_pid=os.getpid())
def complete(ck):
    if not all((ck/(n+'.csv')).exists() for n in RAW) or not (ck/'decisions.json').exists():return False
    try:
        r=pd.read_csv(ck/'rows.csv');d=json.loads((ck/'decisions.json').read_text())
        return len(r)==6 and len(d)==1 and len(set(r.method))==6
    except Exception:return False
def main():
    p=argparse.ArgumentParser();p.add_argument('--replay',action='store_true');p.add_argument('--workers',type=int,default=3);a=p.parse_args()
    assert 1<=a.workers<=3
    c=json.loads((HERE/'protocol.json').read_text());locked=json.loads((HERE/'PROTOCOL_LOCK.json').read_text())['sha256']
    assert sources()==locked
    out=HERE/('reproduction_subset' if a.replay else 'results')
    if a.replay:assert not out.exists();out.mkdir(parents=True)
    else:assert out.exists() and not (out/'SUMMARY.json').exists()
    seeds=[c['final_seeds'][0],c['final_seeds'][-1]] if a.replay else c['final_seeds']
    schedule=[(fold,seed) for fold in c['folds'] for seed in seeds]
    inherited=[];pending=[]
    for fold,seed in schedule:
        ck=out/'checkpoints'/f'{fold["name"]}_zone0_seed{seed}'
        if complete(ck):inherited.append(dict(fold=fold['name'],seed=seed,csv_sha256={n:sha(ck/(n+'.csv')) for n in RAW},decisions_sha256=sha(ck/'decisions.json')))
        else:
            if ck.exists():
                dst=out/'interrupted_checkpoints'/ck.name;dst.parent.mkdir(parents=True,exist_ok=True);assert not dst.exists();ck.rename(dst)
            pending.append((fold,seed,str(out),c))
    start=time.perf_counter()
    dump(out/'ORCHESTRATION_START.json',dict(started_utc=datetime.now(timezone.utc).isoformat(),workers=a.workers,BLAS_threads=1,
        reason='Independent bank scheduling only; avoid unnecessary sequential walltime. Locked sources unchanged; no score-driven selection.',
        source_sha256=locked,orchestrator_sha256=sha(Path(__file__)),replay=a.replay,planned_seeds=seeds,
        inherited_checkpoints=inherited,pending_banks=len(pending)))
    done=[]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futures=[ex.submit(worker,t) for t in pending]
        for f in as_completed(futures):
            r=f.result();done.append(r);dump(out/'ORCHESTRATION_PROGRESS.json',dict(inherited=len(inherited),completed=done,planned=len(schedule)))
            print(f'Market v10 {"replay" if a.replay else "locked resume"} {r["fold"]} seed={r["seed"]} seconds={r["seconds"]:.2f}',flush=True)
    # Check byte identity of all inherited banks before deterministic merging.
    for r in inherited:
        ck=out/'checkpoints'/f'{r["fold"]}_zone0_seed{r["seed"]}'
        assert r['csv_sha256']=={n:sha(ck/(n+'.csv')) for n in RAW}
        assert r['decisions_sha256']==sha(ck/'decisions.json')
    ordered=[out/'checkpoints'/f'{f["name"]}_zone0_seed{s}' for f,s in schedule]
    for name in RAW:
        first_header=None
        with (out/(name+'.csv')).open('wb') as dest:
            for ck in ordered:
                content=(ck/(name+'.csv')).read_bytes();header,body=content.split(b'\n',1)
                if first_header is None:first_header=header;dest.write(header+b'\n')
                else:assert first_header==header
                dest.write(body)
    decisions=[r for ck in ordered for r in json.loads((ck/'decisions.json').read_text())];dump(out/'decisions.json',decisions)
    meta=json.loads((HERE/'DATA_PREFLIGHT.json').read_text());dump(out/'metadata.json',[dict(dataset='household_external',fold=m['fold'],zone=0)|m for m in meta])
    assert sources()==locked
    primary=[] if a.replay else summarize(out)
    dump(out/'SUMMARY.json',dict(completed=True,mode='prespecified_subset_reproduction' if a.replay else 'final',n_seeds=len(seeds),rows=len(schedule)*6,
        bank_fits=len(schedule),primary_comparisons=sum(bool(r['family']) for r in primary),final_tuning=False,conditional_on_one_household=True,
        execution_only_parallel_resume=True,inherited_banks=len(inherited),inherited_bytes_unchanged=True,
        csv_sha256={p.name:sha(p) for p in sorted(out.glob('*.csv'))}))
    dump(out/'TIMING_ORCHESTRATION.json',dict(orchestration_seconds=time.perf_counter()-start,per_bank=done,inherited_bank_count=len(inherited)))
    print('complete',out,flush=True)
if __name__=='__main__':main()
