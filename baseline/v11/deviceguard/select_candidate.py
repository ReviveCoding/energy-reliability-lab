from __future__ import annotations
import json
import pandas as pd
from pathlib import Path
HERE=Path(__file__).resolve().parent
c=json.loads((HERE/'protocol.json').read_text());a=c['v11'];r=pd.read_csv(HERE/'selection/per_seed.csv')
p=r[(r.response_type==a['primary_response'])&(r.budget_per_case==a['primary_budget'])&(r.price==a['primary_price'])]
means=p.groupby(['condition','policy']).total_objective_mse_plus_price.mean().unstack();macro=p.groupby('policy').total_objective_mse_plus_price.mean()
records=[]
for name in a['candidate_pool']:
    harm={s:float(100*(means.loc[s,name]/means.loc[s,'sensitivity_optional']-1)) for s in ('ar1','seasonal')}
    records.append(dict(policy=name,J=float(macro[name]),stable_max_harm_percent=max(harm.values()),eligible=max(harm.values())<=1.,stable_slices=harm))
eligible=[x for x in records if x['eligible']]
best=min(eligible or records,key=lambda x:x['J']);c['v11']['selected_candidate']=best['policy']
(HERE/'protocol.json').write_text(json.dumps(c,indent=2)+'\n')
(HERE/'CANDIDATE_SELECTION.json').write_text(json.dumps(dict(selected=best['policy'],any_stable_eligible=bool(eligible),records=records,selection_seeds=c['selection_seeds'],final_seeds_untouched=c['final_seeds'],final_tuning=False),indent=2)+'\n')
print(json.dumps(dict(selected=best,all=records),indent=2))
