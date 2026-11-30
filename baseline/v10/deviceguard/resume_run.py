"""Memory-bounded execution of the locked study, one seed at a time.

Completed checkpoints are immutable; raw CSVs are joined byte for byte in the
prespecified seed order. No scientific source or chosen parameter is changed.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys
sys.dont_write_bytecode=True
import argparse,json,time,gc,resource,importlib.util
from pathlib import Path
from datetime import datetime,timezone
import pandas as pd
from methods import HERE,study_seed
# The frozen v2 dependency installs a module named 'run'. Load the local locked
# runner by explicit path instead of colliding with that legacy namespace.
spec=importlib.util.spec_from_file_location('device_v10_locked_runner_for_resume',HERE/'run.py')
locked_runner=importlib.util.module_from_spec(spec);sys.modules[spec.name]=locked_runner;spec.loader.exec_module(locked_runner)
sources,sha,dump=locked_runner.sources,locked_runner.sha,locked_runner.dump
from analysis import summarize
RAW=['per_seed','audit_queries','audit_evidence','receipts','decision_audits','query_trace']
def complete(ck):
    if not all((ck/(n+'.csv')).exists() for n in RAW):return False
    try:return len(pd.read_csv(ck/'per_seed.csv'))==5*3*4*6
    except Exception:return False
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--replay',action='store_true');a=ap.parse_args()
    c=json.loads((HERE/'protocol.json').read_text());locked=json.loads((HERE/'PROTOCOL_LOCK.json').read_text())['sha256'];assert sources()==locked
    out=HERE/('reproduction' if a.replay else 'results')
    if a.replay:assert not out.exists();out.mkdir(parents=True)
    else:assert out.exists() and not (out/'SUMMARY.json').exists()
    if a.replay:dump(out/'RUN_START.json',dict(mode='final_reproduction',seeds=c['final_seeds'],source_sha256=locked,threads=1,started_utc=datetime.now(timezone.utc).isoformat()))
    preserved=[]
    for seed in c['final_seeds']:
        ck=out/'checkpoints'/str(seed)
        if complete(ck):preserved.append(dict(seed=seed,sha256={n:sha(ck/(n+'.csv')) for n in RAW}))
        elif ck.exists():
            dst=out/'interrupted_checkpoints'/ck.name;dst.parent.mkdir(parents=True,exist_ok=True);assert not dst.exists();ck.rename(dst)
    dump(out/'RESUME_START.json',dict(source_sha256=locked,preserved=preserved,execution_only=True,source_or_parameter_change=False,
        prior_exit_code=137 if not a.replay else None,cause='abrupt process kill, resource pressure possible but not established' if not a.replay else None,
        runner_sha256=sha(Path(__file__)),replay=a.replay))
    timings=[];start=time.perf_counter()
    for seed in c['final_seeds']:
        ck=out/'checkpoints'/str(seed)
        if complete(ck):continue
        ts=time.perf_counter();part=study_seed(seed,c);ck.mkdir(parents=True)
        for k,rows in part.items():pd.DataFrame(rows).to_csv(ck/(k+'.csv'),index=False,float_format='%.17g')
        del part;gc.collect()
        timings.append(dict(seed=seed,seconds=time.perf_counter()-ts,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        dump(out/'RESUME_PROGRESS.json',dict(completed=timings,preserved=len(preserved)));print(f'Device v10 {"reproduction" if a.replay else "resume"} seed={seed} seconds={timings[-1]["seconds"]:.2f}',flush=True)
    for r in preserved:
        ck=out/'checkpoints'/str(r['seed']);assert r['sha256']=={n:sha(ck/(n+'.csv')) for n in RAW}
    for name in RAW:
        first=None
        with (out/(name+'.csv')).open('wb') as dest:
            for seed in c['final_seeds']:
                raw=(out/'checkpoints'/str(seed)/(name+'.csv')).read_bytes();head,body=raw.split(b'\n',1)
                if first is None:first=head;dest.write(head+b'\n')
                else:assert head==first
                dest.write(body)
    pairs,macro=summarize(out);assert sources()==locked
    dump(out/'SUMMARY.json',dict(completed=True,mode='full16seed_reproduction' if a.replay else 'final',n_seeds=16,rows=16*5*3*4*6,primary_comparisons=sum(bool(r['family']) for r in pairs),
        final_tuning=False,preserved_checkpoints_unchanged=True,scientific_sources_unchanged=True,csv_sha256={p.name:sha(p) for p in sorted(out.glob('*.csv'))}))
    dump(out/'TIMING_RESUME.json',dict(resume_seconds=time.perf_counter()-start,per_seed=timings,preserved_count=len(preserved)))
    print('complete',out,flush=True)
if __name__=='__main__':main()
