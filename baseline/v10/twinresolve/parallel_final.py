"""Two independent one-thread workers; unchanged locked per-seed computation."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import json,time,shutil,argparse,multiprocessing,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pandas as pd
# Frozen parent modules insert their own import roots. Spawn inherits that
# modified sys.path, so explicitly restore this version's entry-point root.
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run import HERE,NUMERIC,hashes,run,summarize

def probe():
    import run as loaded
    assert Path(loaded.__file__).resolve().parent==Path(__file__).resolve().parent
    return str(HERE)

def worker(out,cfg,seeds):
    lock=json.loads((HERE/'protocol_lock.json').read_text());current=hashes()
    assert all(current[k]==lock[k] for k in current)
    run(Path(out),cfg,seeds)
    return str(out)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=HERE/'results')
    parser.add_argument('--workers-output',type=Path,default=HERE/'final_workers')
    parser.add_argument('--probe-only',action='store_true')
    args=parser.parse_args();cfg=json.loads((HERE/'protocol.json').read_text())
    if args.probe_only:
        with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
            futures=[pool.submit(probe) for _ in range(2)]
            print(json.dumps({'worker_import_roots':[f.result() for f in futures]}),flush=True)
        return
    lock=json.loads((HERE/'protocol_lock.json').read_text());current=hashes()
    assert all(current[k]==lock[k] for k in current)
    assert not args.output.exists() and not args.workers_output.exists()
    args.workers_output.mkdir(parents=True);started=time.perf_counter()
    paths=[args.workers_output/f'worker{i}' for i in range(2)]
    ctx=multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=2,mp_context=ctx) as pool:
        futures=[pool.submit(worker,str(paths[i]),cfg,cfg['seeds'][i::2]) for i in range(2)]
        for future in futures:future.result()
    args.output.mkdir();(args.output/'checkpoints').mkdir()
    for name in ['execution_lock.json','protocol.json','external_metadata.json']:
        shutil.copy2(paths[0]/name,args.output/name)
    for i,path in enumerate(paths):
        for seed in cfg['seeds'][i::2]:
            shutil.move(str(path/'checkpoints'/str(seed)),args.output/'checkpoints'/str(seed))
        (path/'CHECKPOINTS_MOVED.json').write_text(json.dumps({'final_directory':str(args.output/'checkpoints'),'seeds':cfg['seeds'][i::2]},indent=2)+'\n')
    for name in NUMERIC:
        frames=[pd.read_csv(args.output/'checkpoints'/str(seed)/name) for seed in cfg['seeds']
                if (args.output/'checkpoints'/str(seed)/name).stat().st_size>1]
        pd.concat(frames,ignore_index=True).to_csv(args.output/name,index=False) if frames else (args.output/name).write_text('')
    summarize(args.output,cfg,time.perf_counter()-started)
    (args.output/'worker_contract.json').write_text(json.dumps({'workers':2,'threads_per_worker':1,
        'seed_partitions':[cfg['seeds'][i::2] for i in range(2)],'computation':'unchanged run.run',
        'aggregation':'move completed seed checkpoints, concatenate in protocol seed order, then summarize'},indent=2)+'\n')
    assert all(hashes()[k]==lock[k] for k in current)

if __name__=='__main__':main()
