"""Read-only numerical-exit accounting from frozen raw fit logs."""
from pathlib import Path
import datetime
import hashlib
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[4]
ART=ROOT/'artifacts/v15/twin'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert (ART/'final/COMPLETION.json').is_file(), 'full final bank must finish before this diagnostic'
reports={};failures=[]
for phase in ['smoke','development','selection','final']:
    root=ART/phase
    tables=[];latent=[]
    for ck in sorted((root/'checkpoints').iterdir()):
        assert (ck/'COMPLETION.json').is_file()
        tables.append(pd.read_csv(ck/'optimizer.csv.gz'))
        latent.append(pd.read_csv(ck/'fits.csv.gz'))
    fits=pd.concat(tables,ignore_index=True);lf=pd.concat(latent,ignore_index=True)
    phase_failures=[]
    for key,group in fits.groupby(['seed','track','condition','scenario','method']):
        previous=None
        for row in group.sort_values('clock').to_dict('records'):
            beta=np.asarray(json.loads(row['beta']),dtype=float)
            if not row['success']:
                initial=np.zeros_like(beta) if previous is None else previous
                entry={'phase':phase,**row,'previous_beta':initial.tolist(),
                    'retained_previous_beta_exactly':bool(np.array_equal(beta,initial)),
                    'objective_finite':bool(np.isfinite(row['objective'])),
                    'objective_minus_zero':float(row['objective']-row['zero_objective'])}
                phase_failures.append(entry);failures.append(entry)
            previous=beta.copy()
    starts=[x for s in lf.fit_attempts for x in json.loads(s)]
    reports[phase]={'offset_fits':len(fits),'unsuccessful_offset_exits':len(phase_failures),
        'fraction_unsuccessful':len(phase_failures)/len(fits),
        'unsuccessful_status_counts':{str(k):int(v) for k,v in fits.loc[~fits.success,'status'].value_counts().items()},
        'failure_objectives_finite':all(x['objective_finite'] for x in phase_failures),
        'failures_retaining_previous_beta_exactly':sum(x['retained_previous_beta_exactly'] for x in phase_failures),
        'failures_accepted_zero':sum(bool(x['accepted_zero']) for x in phase_failures),
        'largest_failure_objective_minus_zero':max((x['objective_minus_zero'] for x in phase_failures),default=None),
        'latent_fits':len(lf),'unsuccessful_latent_fits':int((~lf.fit_success).sum()),
        'latent_initial_starts':len(starts),'unsuccessful_latent_starts':sum(not x['success'] for x in starts),
        'global_optimality_claimed':False}
report={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'audit_script_sha256':sha(__file__),
    'source_lock_sha256':sha(ART/'protocol_lock.json'),'no_runtime_imports':True,'no_experiment_rerun':True,
    'no_rows_removed_or_replaced':True,'performance_impact_of_unsuccessful_exits':'NOT_IDENTIFIED_WITHOUT_A_SEPARATELY_PREREGISTERED_STUDY',
    'interpretation':'finite issued intervals and verified scores do not establish global optimizer convergence',
    'phases':reports}
(ART/'FINAL_OPTIMIZER_DIAGNOSTIC.json').write_text(json.dumps(report,indent=2)+'\n')
pd.DataFrame(failures).to_csv(ART/'FINAL_OPTIMIZER_FAILURE_ROWS.csv',index=False,float_format='%.17g')
print(json.dumps(report,indent=2))
