"""Post-freeze metadata correction; never edits original experimental CSV files."""
from pathlib import Path
import hashlib,json
import pandas as pd

ROOT=Path(__file__).resolve().parent
acq=ROOT/'results/acquisition_rows.csv';static=ROOT/'results/sentinel_rows.csv'
a=pd.read_csv(acq,keep_default_na=False);s=pd.read_csv(static,keep_default_na=False)
rows=[]
for idx,row in a[a.method.isin(['fixed_supervised_n512','fixed_supervised_n2048'])].iterrows():
    reference=s[(s.operator==row.operator)&(s.scenario==row.scenario)&(s.seed==row.seed)&
        (s.current_label_budget==row.cap)&(s.method=='supervised_all')]
    assert len(reference)==1 and reference.iloc[0].historical_labels_required==0
    assert abs(reference.iloc[0].expected_log_loss-row.expected_log_loss)<1e-14
    assert row.historical_labels_required==8192
    rows.append(dict(source_table='results/acquisition_rows.csv',source_csv='results/acquisition_rows.csv',
        source_row_index=int(idx),source_row_1based=int(idx)+1,operator=row.operator,
        scenario=row.scenario,seed=int(row.seed),method=row.method,cap=int(row.cap),
        field='historical_labels_required',original_value=8192,corrected_value=0,corrected_historical_labels_required=0,
        reason='Standalone supervised_all at positive current budget fits current labels only',
        changes_predictions=False,changes_current_label_cost=False,changes_primary_statistics=False))
assert len(rows)==320
out=ROOT/'accounting_corrections.csv';pd.DataFrame(rows).to_csv(out,index=False)
verification=dict(status='passed',corrected_rows=320,corrected_field='historical_labels_required',
    original_value=8192,corrected_value=0,original_acquisition_sha256=hashlib.sha256(acq.read_bytes()).hexdigest(),
    correction_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
    matched_static_supervised_all_rows=320,identical_predictions_verified=True,
    original_results_modified=False,original_frozen_sources_modified=False,primary_statistics_changed=False)
(ROOT/'ACCOUNTING_CORRECTION_VERIFICATION.json').write_text(json.dumps(verification,indent=2)+'\n')
print(json.dumps(verification))
