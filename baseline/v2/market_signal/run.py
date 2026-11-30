#!/usr/bin/env python3
"""Run frozen Market/Signal v2 pilots. No browsing or file preview is performed."""
from __future__ import annotations
import argparse
import hashlib
import json
import time
from pathlib import Path
from common import ROOT, LAB, check_lock, dump, pd
from market import run_market
from signal_methods import run_signal


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=ROOT/"results")
    parser.add_argument("--data",type=Path,default=LAB/"data"/"appliances_energy.csv")
    parser.add_argument("--only",choices=["all","market","signal"],default="all")
    parser.add_argument("--seeds",type=int,nargs="+",help="Optional reproducibility subset; full protocol uses all ten.")
    args=parser.parse_args()
    lock=check_lock()
    cfg=json.loads((ROOT/"config.json").read_text())
    seeds=cfg["seeds"] if args.seeds is None else args.seeds
    if not set(seeds).issubset(cfg["seeds"]):
        raise ValueError("seed subset must come from frozen protocol")
    args.output.mkdir(parents=True,exist_ok=True)
    result={"protocol_version":cfg["protocol_version"],"protocol_lock":lock,"seeds":seeds,
        "full_seed_protocol":seeds==cfg["seeds"],"synthetic_seed_offset":cfg["synthetic_seed_offset"],
        "code_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(ROOT.glob("*.py"))},
        "v1_dependency_sha256":hashlib.sha256((LAB/"market_signal"/"run.py").read_bytes()).hexdigest(),
        "interpretation":"CPU follow-up pilot; descriptive seed intervals; no certified guard or novelty claim."}
    started=time.perf_counter()
    for project in ("market","signal"):
        if args.only not in ("all",project):
            continue
        if project=="market":
            result[project]=run_market(cfg["market"],seeds,cfg["synthetic_seed_offset"],args.data)
        else:
            result[project]=run_signal(cfg["signal"],seeds,cfg["synthetic_seed_offset"])
        for kind in ("rows","aggregate","paired"):
            pd.DataFrame(result[project][kind]).to_csv(args.output/f"{project}_{kind}.csv",index=False)
        result["elapsed_seconds"]=time.perf_counter()-started
        dump(args.output/"results.json",result)
    print(f"Completed {args.output/'results.json'} in {result['elapsed_seconds']:.2f}s",flush=True)


if __name__=="__main__":
    main()
