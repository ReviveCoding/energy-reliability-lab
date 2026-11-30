"""Independent-exec sharding. All scientific functions remain hash-locked."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys
sys.dont_write_bytecode=True
import argparse,json,time
from pathlib import Path
from datetime import datetime,timezone
from methods import HERE
from run import sources,sha,dump
from analysis import summarize
from orchestrate import RAW,worker,complete
def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--shard',type=int);p.add_argument('--merge',action='store_true');p.add_argument('--replay',action='store_true');a=p.parse_args()
    c=json.loads((HERE/'protocol.json').read_text());locked=json.loads((HERE/'PROTOCOL_LOCK.json').read_text())['sha256'];assert sources()==locked
    out=HERE/('reproduction_subset' if a.replay else 'results');planfile=out/'SHARD_PLAN.json'
    if a.prepare:
        if a.replay:assert not out.exists();out.mkdir(parents=True)
        assert not planfile.exists()
        seeds=[c['final_seeds'][0],c['final_seeds'][-1]] if a.replay else c['final_seeds']
        schedule=[dict(fold=f,seed=s) for f in c['folds'] for s in seeds];completed=[];pending=[]
        for t in schedule:
            ck=out/'checkpoints'/f'{t["fold"]["name"]}_zone0_seed{t["seed"]}'
            if complete(ck):completed.append(dict(fold=t['fold']['name'],seed=t['seed'],sha256={n:sha(ck/(n+'.csv')) for n in RAW},decisions_sha256=sha(ck/'decisions.json')))
            else:
                if ck.exists():
                    dst=out/'interrupted_shard_checkpoints'/ck.name;dst.parent.mkdir(parents=True,exist_ok=True);assert not dst.exists();ck.rename(dst)
                pending.append(dict(**t,shard=len(pending)%3))
        dump(planfile,dict(created_utc=datetime.now(timezone.utc).isoformat(),scientific_source_sha256=locked,orchestrator_sha256=sha(Path(__file__)),
            max_independent_exec_processes=3,threads_per_process=1,replay=a.replay,seeds=seeds,schedule=schedule,completed_preserved=completed,pending=pending,
            execution_only=True,score_driven_selection=False,previous_pool_failure='BrokenProcessPool; abrupt worker termination; cause not established' if not a.replay else None))
        print('plan',len(completed),'preserved',len(pending),'pending');return
    plan=json.loads(planfile.read_text());assert plan['scientific_source_sha256']==locked
    if a.shard is not None:
        assert a.shard in [0,1,2];done=[];start=time.perf_counter()
        for t in [x for x in plan['pending'] if x['shard']==a.shard]:
            ck=out/'checkpoints'/f'{t["fold"]["name"]}_zone0_seed{t["seed"]}'
            if complete(ck):continue
            r=worker((t['fold'],t['seed'],str(out),c));done.append(r)
            dump(out/f'SHARD_PROGRESS_{a.shard}.json',dict(completed=done,seconds=time.perf_counter()-start))
            print(f'Market shard{a.shard} {r["fold"]} seed={r["seed"]} seconds={r["seconds"]:.2f}',flush=True)
        dump(out/f'SHARD_DONE_{a.shard}.json',dict(completed=True,records=done,scientific_sources_unchanged=sources()==locked));return
    assert a.merge
    ordered=[out/'checkpoints'/f'{t["fold"]["name"]}_zone0_seed{t["seed"]}' for t in plan['schedule']]
    assert all(complete(ck) for ck in ordered)
    for x in plan['completed_preserved']:
        ck=out/'checkpoints'/f'{x["fold"]}_zone0_seed{x["seed"]}'
        assert x['sha256']=={n:sha(ck/(n+'.csv')) for n in RAW};assert x['decisions_sha256']==sha(ck/'decisions.json')
    for name in RAW:
        header0=None
        with (out/(name+'.csv')).open('wb') as dest:
            for ck in ordered:
                header,body=(ck/(name+'.csv')).read_bytes().split(b'\n',1)
                if header0 is None:header0=header;dest.write(header+b'\n')
                else:assert header==header0
                dest.write(body)
    dump(out/'decisions.json',[r for ck in ordered for r in json.loads((ck/'decisions.json').read_text())])
    metadata=json.loads((HERE/'DATA_PREFLIGHT.json').read_text());dump(out/'metadata.json',[dict(dataset='household_external',fold=m['fold'],zone=0)|m for m in metadata])
    comparisons=[] if a.replay else summarize(out)
    assert sources()==locked
    dump(out/'SUMMARY.json',dict(completed=True,mode='prespecified4bank_reproduction' if a.replay else 'final',n_seeds=len(plan['seeds']),rows=len(ordered)*6,bank_fits=len(ordered),
        primary_comparisons=sum(bool(r['family']) for r in comparisons),final_tuning=False,scientific_source_hashes_unchanged=True,conditional_on_one_household=True,
        deterministic_byte_merge=True,preserved_checkpoints_unchanged=True,csv_sha256={p.name:sha(p) for p in sorted(out.glob('*.csv'))}))
    print('merged',out,flush=True)
if __name__=='__main__':main()
