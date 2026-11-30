"""Select a gain-regression prior/ridge using only development households."""
from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys
sys.dont_write_bytecode=True
import json,copy
from pathlib import Path
import numpy as np,pandas as pd
from methods import fit_gain,HERE

def main():
    c=json.loads((HERE/'protocol.json').read_text())
    rows=pd.read_csv(HERE/'development/audit_queries.csv')
    rows=rows[(rows.audit_kind=='fixed')&(rows.price==-1.)]
    records=[]
    for prior in ('zero','source_score'):
      for ridge in c['v11']['ridge_candidates']:
        cfg=copy.deepcopy(c);cfg['v11']['gain_prior']=prior;cfg['v11']['selected_ridge']=ridge
        for keys,g in rows.groupby(['seed','condition','response_type']):
          for fold in (0,1):
            tr=g[g.household_index%2!=fold].to_dict('records');va=g[g.household_index%2==fold].to_dict('records')
            model=fit_gain(tr,cfg);errors=[]
            for r in va:
                m=model[r['state']];x=np.array([r[f'x{j}'] for j in range(6)]);z=(x-m['mean'])/m['scale']
                pred=float(z@m['coef']+(r['base_score'] if m['source_score_prior'] else 0.))
                errors.append((r['fitted_actual_gain']-pred)**2)
            records.append(dict(prior=prior,ridge=ridge,seed=keys[0],condition=keys[1],response_type=keys[2],fold=fold,heldout_gain_mse=float(np.mean(errors)),heldout_households=16))
    cv=pd.DataFrame(records);cv.to_csv(HERE/'development/gain_cv.csv',index=False,float_format='%.17g')
    score=cv.groupby(['prior','ridge'],as_index=False).heldout_gain_mse.mean().sort_values(['heldout_gain_mse','ridge'],ascending=[True,False])
    score.to_csv(HERE/'development/gain_cv_summary.csv',index=False,float_format='%.17g')
    best=score.iloc[0];c['v11']['gain_prior']=best['prior'];c['v11']['selected_ridge']=float(best.ridge)
    c['v11']['selected_se']=0.;c['v11']['se_candidates']=[0.]
    c['v11']['selection_rule']='Development fixed-audit data only: 2fold disjoint-household prediction MSE selects zero/source-score gain prior and ridge among0.1/1/10. SE multiplier fixed0; no confidence guarantee. Four separate selection seeds select the candidate by primary5conditionJ with stable harm<=1percent; if none pass, choose lowestJ and flag failure. Final frozen.'
    (HERE/'protocol.json').write_text(json.dumps(c,indent=2)+'\n')
    report=dict(selected_gain_prior=best['prior'],selected_ridge=float(best.ridge),se_multiplier=0.,
        development_seeds=c['development_seeds'],selection_seeds_untouched=c['selection_seeds'],final_seeds_untouched=c['final_seeds'],
        selection_criterion='2fold household-heldout exact paired gain MSE across5conditions3responses; never final labels',
        reason_added_prior='Initial debug found absolute gain regression can discard useful original ranking; residual-to-source-score prior added before selection/final. Initial code/results retained.')
    (HERE/'DEVELOPMENT_SELECTION.json').write_text(json.dumps(report,indent=2)+'\n')
    print(score.to_string(index=False));print(json.dumps(report,indent=2))

if __name__=='__main__':main()
