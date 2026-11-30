from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys
sys.dont_write_bytecode=True
import argparse,json
from methods import HERE
from analysis import read_csv,gain_cv,dump,primary_frame,safety_gates,sha

def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['learner','candidate']);args=ap.parse_args()
    assert not (HERE/'PROTOCOL_LOCK.json').exists()
    c=json.loads((HERE/'protocol.json').read_text());a=c['v12']
    if args.stage=='learner':
        source=HERE/'development/audit_queries.csv';cv,score=gain_cv(read_csv(source),c)
        cv.to_csv(HERE/'development/gain_cv.csv',index=False,float_format='%.17g')
        score.to_csv(HERE/'development/gain_cv_summary.csv',index=False,float_format='%.17g')
        best=score.iloc[0];a['selected_ridge']=float(best.ridge);a['selected_gain_prior']=best.prior
        report=dict(selected_ridge=a['selected_ridge'],selected_prior=a['selected_gain_prior'],cv_rows=len(cv),
            responses=sorted(cv.response_type.unique()),expected_rows=720,all_combinations_present=len(cv)==720,
            source_sha256=sha(source),development_seeds=c['development_seeds'],final_seeds_untouched=True,
            v11_reference_ridge=c['v11']['selected_ridge'],v11_reference_prior=c['v11']['gain_prior'],
            old_corrected_cv_not_used_for_selection=True,ranking=score.to_dict('records'))
        dump(HERE/'DEVELOPMENT_SELECTION.json',report)
    else:
        source=HERE/'selection/per_seed.csv';p=primary_frame(read_csv(source),c)
        macro=p.groupby('policy').total_objective_mse_plus_price.mean();records=[]
        for name in a['candidate_pool']:
            gates=safety_gates(p,name)
            records.append(dict(policy=name,J=float(macro[name]),eligible=gates['all_passed'],gates=gates))
        eligible=[r for r in records if r['eligible']]
        best=min(eligible or records,key=lambda r:(r['J'],a['candidate_pool'].index(r['policy'])))
        a['selected_candidate']=best['policy']
        report=dict(selected=best['policy'],any_eligible=bool(eligible),records=records,source_sha256=sha(source),
            selection_seeds=c['selection_seeds'],final_seeds_untouched=True,no_final_tuning=True)
        dump(HERE/'CANDIDATE_SELECTION.json',report)
    dump(HERE/'protocol.json',c);print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
