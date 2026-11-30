from __future__ import annotations
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1")
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time
import numpy as np
import pandas as pd
import scipy
import sklearn
import physical
import twin


def clean(obj):
    if isinstance(obj,dict):
        return {str(k):clean(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj,float) and not np.isfinite(obj):
        return None
    return obj


def aggregate(df,group,metrics):
    rows=[]
    for keys,data in df.groupby(group,dropna=False):
        if not isinstance(keys,tuple): keys=(keys,)
        for metric in metrics:
            x=data[metric].dropna().to_numpy(dtype=float)
            mean=float(np.mean(x)) if len(x) else np.nan
            std=float(np.std(x,ddof=1)) if len(x)>1 else 0.0
            half=2.262*std/np.sqrt(len(x)) if len(x)==10 else np.nan
            rows.append(dict(zip(group,keys))|dict(metric=metric,n=len(x),mean=mean,std=std,
                         t95_lower=mean-half,t95_upper=mean+half))
    return pd.DataFrame(rows)


def paired_physical(df):
    out=[]
    metrics=["response_mae_kwh","trajectory_mae_kwh"]
    for (scenario,budget),group in df[df.budget>0].groupby(["scenario","budget"]):
        p=group[group.selector=="editable_feature_information"].set_index("seed")
        for comparator in ("uniform","full_feature_information","frozen_base"):
            b=(df[(df.scenario==scenario)&(df.selector==comparator)] if comparator=="frozen_base"
               else group[group.selector==comparator]).set_index("seed")
            for metric in metrics:
                delta=(p[metric]-b[metric]).sort_index().to_numpy()
                std=float(delta.std(ddof=1))
                out.append(dict(scenario=scenario,budget=int(budget),comparator=comparator,
                    metric=metric,mean_difference=float(delta.mean()),std_difference=std,
                    t95_lower=float(delta.mean()-2.262*std/np.sqrt(len(delta))),
                    t95_upper=float(delta.mean()+2.262*std/np.sqrt(len(delta))),
                    wins=int((delta<0).sum()),n=len(delta)))
    return pd.DataFrame(out)


def paired_twin(df):
    out=[]
    for (track,scenario),group in df.groupby(["track","scenario"]):
        p=group[group.method=="replacement"].set_index("seed")
        for comparator in sorted(set(group.method)-{"replacement"}):
            b=group[group.method==comparator].set_index("seed")
            for metric in ("mean_interval_score","mean_width","coverage_error_abs"):
                delta=(p[metric]-b[metric]).sort_index().to_numpy()
                std=float(delta.std(ddof=1))
                out.append(dict(track=track,scenario=scenario,comparator=comparator,
                    metric=metric,mean_difference=float(delta.mean()),std_difference=std,
                    t95_lower=float(delta.mean()-2.262*std/np.sqrt(len(delta))),
                    t95_upper=float(delta.mean()+2.262*std/np.sqrt(len(delta))),
                    wins=int((delta<0).sum()),n=len(delta)))
    return pd.DataFrame(out)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=Path(__file__).with_name("protocol.json"))
    parser.add_argument("--output",type=Path,default=Path(__file__).with_name("results"))
    parser.add_argument("--uci-data",type=Path,default=Path(__file__).parents[1]/"data"/"appliances_energy.csv")
    parser.add_argument("--only",choices=["all","physical","twin"],default="all")
    args=parser.parse_args()
    config=json.loads(args.config.read_text())
    args.output.mkdir(parents=True,exist_ok=True)
    start=time.time()
    summary={"protocol_sha256":hashlib.sha256(args.config.read_bytes()).hexdigest(),
      "environment":{"python":platform.python_version(),"numpy":np.__version__,
        "scipy":scipy.__version__,"pandas":pd.__version__,"sklearn":sklearn.__version__},
      "physical_checks":physical.mechanism_checks(),"twin_checks":twin.mechanism_checks()}
    if args.only in ("all","physical"):
        rows,queries=physical.run_physical(config)
        frame=pd.DataFrame(rows)
        frame.to_csv(args.output/"physical_per_seed.csv",index=False)
        pd.DataFrame(queries).to_csv(args.output/"physical_query_ledger.csv",index=False)
        aggregate(frame,["scenario","budget","selector"],
            ["response_mae_kwh","trajectory_mae_kwh","raw_soc_violation_rate",
             "raw_operating_band_violation_rate","anchor_max_change_kwh"]).to_csv(args.output/"physical_aggregate.csv",index=False)
        paired_physical(frame).to_csv(args.output/"physical_paired.csv",index=False)
        summary["physical_rows"]=len(frame)
        summary["physical_max_anchor_change_kwh"]=float(frame.anchor_max_change_kwh.max())
        summary["physical_max_capacity_violation_rate"]=float(frame.raw_soc_violation_rate.max())
        print("physical finished",len(frame),"rows",flush=True)
    if args.only in ("all","twin"):
        rows,issues,events,metadata,pred=twin.run_twin(config,args.uci_data if args.uci_data.exists() else None)
        frame=pd.DataFrame(rows)
        frame.to_csv(args.output/"twin_per_seed.csv",index=False)
        pd.DataFrame(issues).to_csv(args.output/"twin_issuance_ledger_seed0.csv",index=False)
        pd.DataFrame(events).to_csv(args.output/"twin_event_ledger_seed0.csv",index=False)
        aggregate(frame,["track","scenario","method"],
            ["coverage","coverage_error_abs","mean_width","mean_interval_score","risk_brier"]).to_csv(args.output/"twin_aggregate.csv",index=False)
        paired_twin(frame).to_csv(args.output/"twin_paired.csv",index=False)
        if pred is not None: pred.to_csv(args.output/"uci_base_test_predictions.csv",index=False)
        (args.output/"uci_metadata.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2))
        summary["twin_rows"]=len(frame)
        summary["twin_max_finite_identity_error"]=float(frame.finite_identity_error.max())
        summary["twin_max_drained_accounting_error"]=float(frame.drained_accounting_error.max())
        summary["uci_metadata"]=metadata
        print("twin finished",len(frame),"rows",flush=True)
    summary["elapsed_seconds"]=time.time()-start
    summary_path=args.output/("run_summary.json" if args.only=="all" else f"{args.only}_run_summary.json")
    summary_path.write_text(json.dumps(clean(summary),ensure_ascii=False,indent=2))
    print(json.dumps(clean(summary),ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
