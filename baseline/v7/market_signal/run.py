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
from offline import run_offline
from sentinel import run_information
from primary_analysis import analyze


def debug_config(cfg):
    cfg=copy.deepcopy(cfg);cfg['seeds']=[9915103]
    cfg['market'].update(warmup_checkpoints=[40,80],candidate_steps=10,synthetic_rows=1800)
    cfg['offline'].update(fit_episodes=160,contract_episodes=40,tune_episodes=40,select_episodes=80,test_episodes=100)
    cfg['sentinel'].update(historical_per_class=[128],event_budgets=[128],current_label_budgets=[0,32,128],policy_caps=[32,128],test_samples=100)
    return cfg


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);p.add_argument('--debug',action='store_true');p.add_argument('--only',choices=['market','offline','sentinel'])
    args=p.parse_args();cfg=json.loads((ROOT/'config.json').read_text());lock={} if args.debug else check_lock()
    if args.debug:cfg=debug_config(cfg)
    if not args.output.is_absolute():raise ValueError('An absolute output path is required')
    out=args.output.resolve()
    if not out.is_relative_to(ROOT):raise ValueError('Output must stay within v7/market_signal')
    if out.exists():raise ValueError('Fresh output directory required')
    out.mkdir(parents=True);start=time.perf_counter();runtimes={};summary={}
    manifest=dict(debug=args.debug,seeds=cfg['seeds'],lock=lock,threads=1,python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,command=sys.argv)
    dump(out/'RUN_START.json',manifest)
    try:
        for module in ([args.only] if args.only else ['market','offline','sentinel']):
            before=time.perf_counter()
            if module=='market':result=run_market(cfg[module],cfg['seeds'],cfg['offsets'][module],None if args.debug else LAB/'data/appliances_energy.csv')
            elif module=='offline':result=run_offline(cfg[module],cfg['seeds'],cfg['offsets'][module])
            else:
                result,policy=run_information(cfg[module],cfg['seeds'],cfg['offsets'][module])
                write_tables(out,'acquisition',policy)
                dump(out/'acquisition_decisions.json',{k:v for k,v in policy.items() if k not in ('rows','aggregate','paired')})
                summary['acquisition']={'rows':len(policy['rows'])}
            write_tables(out,module,result)
            for extra in ('costs','diagnostics','factorial','audit'):
                if extra in result:pd.DataFrame(result.pop(extra)).to_csv(out/f'{module}_{extra}.csv',index=False,float_format='%.17g')
            dump(out/f'{module}_decisions.json',{k:v for k,v in result.items() if k not in ('rows','aggregate','paired')})
            summary[module]={'rows':len(result['rows'])};runtimes[module]=time.perf_counter()-before
        summary['primary_contrasts']={'rows':analyze(out)}
        dump(out/'summary.json',dict(**manifest,projects=summary,completed=True));dump(out/'runtime.json',dict(modules_seconds=runtimes,total_seconds=time.perf_counter()-start))
        dump(out/'result_sha256.json',{f.name:digest(f) for f in sorted(out.glob('*.csv'))})
    except BaseException as error:
        dump(out/'failure.json',dict(error=str(error),type=type(error).__name__,traceback=traceback.format_exc(),completed=summary));raise
    print(json.dumps(dict(rows=summary,runtime_seconds=runtimes)),flush=True)

if __name__=='__main__':main()
