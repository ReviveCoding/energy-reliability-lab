#!/usr/bin/env python3
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import sys
sys.dont_write_bytecode=True
import argparse,copy,json,time,traceback,platform
from pathlib import Path
import numpy as np,pandas as pd,scipy
from common import ROOT,LAB,dump,digest,check_lock,write_tables
from market import run_market
from diagnostic import run_diagnostic
from offline import run_offline
from online import run_online

def debug_config(cfg):
    cfg=copy.deepcopy(cfg);cfg['seeds']=[991]
    cfg['market'].update(warmup_checkpoints=[40,80],candidate_steps=10,synthetic_rows=1400)
    cfg['diagnostic'].update(base_fit=80,recalibration_fit=40,residual_fit=80,gamma_calibration=40,test_observations=100,updates=20)
    cfg['offline'].update(fit_episodes=160,contract_episodes=40,tune_episodes=40,select_episodes=80,test_episodes=100)
    cfg['online'].update(fit_episodes=160,stream_episodes=96)
    return cfg

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--only',choices=['market','diagnostic','offline','online'])
    p.add_argument('--seeds');p.add_argument('--without-uci',action='store_true');p.add_argument('--debug',action='store_true');args=p.parse_args()
    cfg=json.loads((ROOT/'config.json').read_text());lock={} if args.debug else check_lock()
    if args.debug:cfg=debug_config(cfg)
    seeds=[int(x) for x in args.seeds.split(',')] if args.seeds else cfg['seeds']
    if any(s not in cfg['seeds'] for s in seeds):raise ValueError('Unregistered seed')
    out=args.output.resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('Fresh empty output directory required')
    out.mkdir(parents=True,exist_ok=True)
    manifest=dict(debug=args.debug,seeds=seeds,registered_full_seeds=not args.debug and seeds==cfg['seeds'],lock=lock,
        python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,threads=1,
        uci_status='reused exploratory' if not args.without_uci else 'not run',command=sys.argv)
    dump(out/'RUN_START.json',manifest);summary={};runtime={};start=time.perf_counter()
    try:
        for key in ([args.only] if args.only else ['market','diagnostic','offline','online']):
            before=time.perf_counter()
            if key=='market':result=run_market(cfg[key],seeds,cfg['offsets'][key],None if args.without_uci or args.debug else LAB/'data/appliances_energy.csv')
            elif key=='diagnostic':result=run_diagnostic(cfg[key],seeds,cfg['offsets'][key])
            elif key=='offline':result=run_offline(cfg[key],seeds,cfg['offsets'][key])
            else:result=run_online(cfg[key],seeds,cfg['offsets'][key])
            write_tables(out,key,result)
            for extra in ('trace','costs','structural_diagnostics'):
                if extra in result:pd.DataFrame(result.pop(extra)).to_csv(out/f'{key}_{extra}.csv',index=False,float_format='%.17g')
            dump(out/f'{key}_decisions.json',{k:v for k,v in result.items() if k not in ('rows','aggregate','paired')})
            summary[key]=dict(rows=len(result['rows']));runtime[key]=time.perf_counter()-before
        dump(out/'summary.json',dict(**manifest,projects=summary,completed=True))
        dump(out/'runtime.json',dict(modules_seconds=runtime,total_seconds=time.perf_counter()-start))
        dump(out/'result_sha256.json',{f.name:digest(f) for f in sorted(out.glob('*.csv'))})
    except BaseException as error:
        dump(out/'failure.json',dict(error=str(error),type=type(error).__name__,traceback=traceback.format_exc(),completed=summary))
        raise
    print(json.dumps(dict(rows=summary,runtime_seconds=runtime)),flush=True)

if __name__=='__main__':main()
