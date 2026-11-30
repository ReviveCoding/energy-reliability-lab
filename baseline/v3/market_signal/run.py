#!/usr/bin/env python3
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import sys
sys.dont_write_bytecode=True
import argparse,json,platform,time,traceback
from pathlib import Path
import numpy as np,pandas as pd,scipy
from common import ROOT,LAB,check_lock,dump,digest,write_tables
from market import run_market
from signal_offline import run_offline
from signal_online import run_online

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=ROOT/'results')
    parser.add_argument('--only',choices=['market','offline','online'])
    parser.add_argument('--seeds',help='Comma-separated subset; omission executes the full frozen seeds')
    parser.add_argument('--without-uci',action='store_true')
    args=parser.parse_args();lock=check_lock();cfg=json.loads((ROOT/'config.json').read_text())
    seeds=[int(s) for s in args.seeds.split(',')] if args.seeds else cfg['seeds']
    if any(s not in cfg['seeds'] for s in seeds):raise ValueError('Unregistered seed')
    output=args.output.resolve()
    if output.exists() and any(output.iterdir()):raise ValueError('Use a fresh empty output directory')
    output.mkdir(parents=True,exist_ok=True)
    sources={str(p.relative_to(LAB)):digest(p) for p in sorted(ROOT.glob('*.py'))}
    sources.update({str(p.relative_to(LAB)):digest(p) for p in [LAB/'market_signal/run.py',LAB/'v2/market_signal/signal_methods.py']})
    manifest=dict(protocol=lock,source_sha256=sources,seeds=seeds,full_seeds=seeds==cfg['seeds'],
        python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,
        uci_sha256=digest(LAB/'data/appliances_energy.csv'),command=sys.argv)
    dump(output/'RUN_START.json',manifest);results={};started=time.perf_counter()
    try:
        for key in ([args.only] if args.only else ['market','offline','online']):
            before=time.perf_counter()
            if key=='market': result=run_market(cfg[key],seeds,cfg['fresh_seed_base'],None if args.without_uci else LAB/'data/appliances_energy.csv');prefix='market'
            elif key=='offline': result=run_offline(cfg['signal'],seeds,cfg['fresh_seed_base']);prefix='signal_offline'
            else:result=run_online(cfg['online'],seeds,cfg['fresh_seed_base']);prefix='signal_online'
            write_tables(output,prefix,result)
            trace=result.pop('trace',None)
            if trace is not None:pd.DataFrame(trace).to_csv(output/'signal_online_trace.csv',index=False)
            dump(output/f'{prefix}_details.json',{k:v for k,v in result.items() if k not in ('rows','aggregate','paired')})
            results[key]=dict(rows=len(result['rows']),runtime_seconds=time.perf_counter()-before)
        dump(output/'summary.json',dict(**manifest,projects=results,runtime_seconds=time.perf_counter()-started))
        dump(output/'result_sha256.json',{p.name:digest(p) for p in sorted(output.glob('*.csv'))})
    except BaseException as error:
        dump(output/'failure.json',dict(error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc(),completed=results))
        raise
    print(json.dumps(results),flush=True)

if __name__=='__main__':main()
