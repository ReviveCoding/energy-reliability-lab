"""Post-lock independent target/mask audit, no experiment/runtime imports."""
from pathlib import Path
import datetime
import hashlib
import json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[4]
ART=ROOT/'artifacts/v15/twin'
CONTRACT=json.loads((ROOT/'config/v15_external_contract.json').read_text())
SOURCE=ROOT.parent/'external_opsd/household_data_60min_singleindex.csv'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
lock=json.loads((ART/'protocol_lock.json').read_text())
receipt=json.loads((ART/'final/RUN_START.json').read_text())
assert receipt['heldout_target_access_begins_after_this_receipt']
assert lock['external_csv_sha256']==sha(SOURCE)==CONTRACT['csv_sha256']
for rel,digest in lock['source_sha256'].items():assert sha(ROOT/rel)==digest
for rel,digest in lock['prepared_development_sha256'].items():assert sha(ART/rel)==digest
cutoff=pd.Timestamp(CONTRACT['final_stop'])
timestamps=pd.to_datetime(pd.read_csv(SOURCE,usecols=['utc_timestamp']).utc_timestamp,utc=True)
nrows=int(timestamps.searchsorted(cutoff))
cols=['utc_timestamp','interpolated']+[s+'_grid_import' for s in CONTRACT['selected_sites']]
f=pd.read_csv(SOURCE,usecols=cols,nrows=nrows)
f.utc_timestamp=pd.to_datetime(f.utc_timestamp,utc=True)
assert f.utc_timestamp.max()<cutoff
f=f.set_index('utc_timestamp').reindex(pd.date_range(timestamps.iloc[0],cutoff-pd.Timedelta(hours=1),freq='h'))
result=[]
for phase in ['development','final']:
    prep=ART/('prepared_'+phase)
    for site in CONTRACT['selected_sites']:
        col=site+'_grid_import';values=pd.to_numeric(f[col],errors='coerce')
        marker=f.interpolated.fillna('').str.lower().str.contains(col.lower(),regex=False)
        good=values.notna() & ~marker & values.shift(1).notna() & ~marker.shift(1,fill_value=True)
        energy=values-values.shift(1)
        good=good & np.isfinite(energy) & energy.ge(0)
        native=energy.where(good)
        name=site+'_'+phase
        z=np.load(prep/(name+'.npz'))
        times=pd.to_datetime(z['issue_utc_ns'],utc=True)
        expected=native.reindex(times).to_numpy()
        reconstructed=z['y']*float(z['scale'])+z['centers']
        np.testing.assert_array_equal(np.isfinite(expected),np.isfinite(reconstructed))
        np.testing.assert_allclose(expected,reconstructed,rtol=0,atol=1e-12,equal_nan=True)
        np.testing.assert_array_equal(z['native_available_utc_ns']-z['issue_utc_ns'],np.full(len(times),3600*10**9))
        assert np.all(np.diff(z['issue_utc_ns'])==3600*10**9)
        start=pd.Timestamp(CONTRACT[phase+'_start']);stop=pd.Timestamp(CONTRACT[phase+'_stop'])
        assert times[24]==start and times[-1]+pd.Timedelta(hours=1)==stop
        scored=expected[24:];half=len(scored)//2
        meta=json.loads((prep/(name+'.json')).read_text())
        assert meta['n_observed']==int(np.isfinite(scored).sum())
        if phase=='final':
            assert min(np.isfinite(scored[:half]).sum(),np.isfinite(scored[half:]).sum())>=1000
        result.append(dict(phase=phase,site=site,calendar_hours=len(scored),observed=int(np.isfinite(scored).sum()),
            first_half_observed=int(np.isfinite(scored[:half]).sum()),second_half_observed=int(np.isfinite(scored[half:]).sum()),
            first120_observed=int(np.isfinite(scored[:120]).sum()),missing=int(np.isnan(scored).sum()),
            largest_roundtrip_error=float(np.nanmax(np.abs(expected-reconstructed))),
            target_fill=False,clock_compression=False,model_bytes_match_pre_final_lock=True,
            prepared_npz_sha256=sha(prep/(name+'.npz'))))
report=dict(verified=True,audit_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    no_project_runtime_imports=True,no_experiment_rerun=True,source_sha256=sha(SOURCE),
    audit_script_sha256=sha(__file__),source_contract_sha256=sha(ROOT/'config/v15_external_contract.json'),
    final_lock_sha256=sha(ART/'protocol_lock.json'),real_target=True,real_revision_archive=False,
    independent_households=2,shared_households_with_market=True,checks=result)
(ART/'INDEPENDENT_EXTERNAL_TARGET_RECONSTRUCTION.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
