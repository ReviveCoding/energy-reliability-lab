"""Post-run accounting and reproducibility audit; does not change experiment code."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import binomtest
from common import ROOT,dump,check_lock,digest
from online import binomial_interval


def read_csv(name):
    frame=pd.read_csv(ROOT/'results'/name,keep_default_na=False)
    identifiers={'dataset','objective','method','family','selector','dgp','prior_mode','contract_source','scenario','operator','status','confidence_assumptions'}
    for col in frame:
        if col not in identifiers:
            converted=pd.to_numeric(frame[col].replace('',np.nan),errors='coerce')
            if converted.notna().any():frame[col]=converted
    return frame


def main():
    expected={'market':(['dataset','objective','seed','method'],576),'offline':(['dgp','prior_mode','contract_source','seed','method'],576),
        'online':(['scenario','seed','method'],192),'information':(['operator','law_samples_per_class','pending_observations','scenario','seed','method'],1152)}
    check_lock();frames={};checks={}
    for name,(keys,n) in expected.items():
        df=read_csv(name+'_rows.csv');frames[name]=df
        assert len(df)==n and not df.duplicated(keys).any()
        assert set(df.seed)=={7103,7159,7211,7267,7321,7373,7433,7489}
        assert df.groupby([c for c in keys if c!='seed'],dropna=False).size().eq(8).all()
        nums=df.select_dtypes(include=[np.number]);assert not np.isinf(nums.to_numpy()).any()
        checks[name]=dict(rows=len(df),groups=n//8,seeds_per_group=8,unique_keys=True)
    off=frames['offline'];assert 'null' in off.dgp.values;assert off.max_coherence_error.max()<3e-9 and off.root_leaf_error.max()<3e-9
    checks['coherence']=dict(max_local=float(off.max_coherence_error.max()),max_root_leaf=float(off.root_leaf_error.max()))
    online=frames['online'];assert online.target_receipts.eq(640).all() and online.event_receipts.eq(1280).all() and online.issued_tree_mutations.eq(0).all()
    sets=online[online.method.str.startswith('joint_set')];assert sets.scheduled_checks.eq(80).all()
    checks['online']=dict(**checks['online'],all_timing_counts_match=True,issued_tree_mutations=0,checks_per_set_method=80,
        adoptions=int(sets.adoptions.sum()),empty_sets=int(sets.empty_sets.sum()))
    info=frames['information'];assert (info.historical_label_cost==4*info.law_samples_per_class).all();assert (info.event_cost==info.pending_observations).all()
    keys=['operator','law_samples_per_class','pending_observations','seed','method'];a=info[info.scenario=='prior_shift'].set_index(keys).alpha;b=info[info.scenario=='same_events_law_shift'].set_index(keys).alpha
    assert a.equals(b);checks['information']['indistinguishable_decisions_equal']=True
    details=json.loads((ROOT/'results/market_decisions.json').read_text())['decisions'];oof=0
    for setting in details:
        for name,log in setting['selection'].items():
            for candidate in log['inner']:
                for fold in candidate:
                    if 'fit_max' in fold:
                        assert fold['fit_max']+5<fold['validation_min']<log['gate_min'];oof+=1
    checks['market']['purged_oof_fit_records']=oof
    cp_cases=[]
    for k,n in [(0,1),(1,1),(0,17),(5,17),(17,17)]:
        ours=binomial_interval(k,n,.007);ref=binomtest(k,n).proportion_ci(.993,method='exact');err=max(abs(ours[0]-ref.low),abs(ours[1]-ref.high));assert err<1e-11;cp_cases.append(dict(k=k,n=n,error=err))
    checks['clopper_pearson_independent_scipy_api']=cp_cases
    pairs=[]
    for src in sorted((ROOT/'results').glob('*.csv')):
        dst=ROOT/'reproduced'/src.name;assert dst.is_file();one,two=digest(src),digest(dst);assert one==two
        pairs.append(dict(file=src.name,sha256=one,byte_identical=True))
    assert len(pairs)==14
    dump(ROOT/'reproduction.json',dict(passed=True,csv_files=len(pairs),original=str(ROOT/'results'),reproduced=str(ROOT/'reproduced'),comparisons=pairs,
        interpretation='Same frozen seeds/code independently re-executed; not additional independent data evidence'))
    dump(ROOT/'audit_results.json',dict(passed=True,checks=checks,primary_rows=sum(x[1] for x in expected.values()),source_lock_matches=True))
    print(json.dumps(dict(passed=True,primary_rows=2496,csv_reproduced=len(pairs))))

if __name__=='__main__':main()
