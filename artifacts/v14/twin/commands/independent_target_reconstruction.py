"""Read-only raw-meter reconstruction, independent of all experiment modules."""
import os
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
ART = ROOT / 'artifacts/v14/twin'
RAW = ROOT.parent / 'external_opsd/household_data_60min_singleindex.csv'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def main():
    lock = json.loads((ART / 'protocol_lock.json').read_text())
    receipt = json.loads((ART / 'final/RUN_START.json').read_text())
    metadata = json.loads((ART / 'prepared_final/PREPARATION.json').read_text())
    assert datetime.fromisoformat(lock['locked_utc']) < datetime.fromisoformat(receipt['started_utc'])
    assert sha(RAW) == lock['external_csv_sha256']
    assert all(sha(ROOT / name) == value for name, value in lock['source_sha256'].items())
    sites = ['DE_KN_residential5', 'DE_KN_residential6']
    stamp = pd.to_datetime(pd.read_csv(RAW, usecols=['utc_timestamp']).utc_timestamp, utc=True)
    assert stamp.is_monotonic_increasing and not stamp.duplicated().any()
    end = pd.Timestamp('2019-01-01', tz='UTC')
    nrows = int(stamp.searchsorted(end))
    columns = ['utc_timestamp', 'interpolated'] + [s + '_grid_import' for s in sites]
    original = pd.read_csv(RAW, usecols=columns, nrows=nrows)
    original.utc_timestamp = pd.to_datetime(original.utc_timestamp, utc=True)
    assert original.utc_timestamp.max() < end
    # One preceding endpoint plus all24 warmup and8,760 scored hourly origins.
    grid = pd.date_range('2017-12-30T23:00:00Z', '2018-12-31T23:00:00Z', freq='h')
    aligned = original.set_index('utc_timestamp').reindex(grid)
    issue_ns = grid[1:].asi8
    assert len(issue_ns) == 8784 and np.all(np.diff(issue_ns) == 3600 * 10**9)
    evaluation = issue_ns >= pd.Timestamp('2018-01-01', tz='UTC').value
    assert int(evaluation.sum()) == 8760
    markers = aligned.interpolated.fillna('').astype(str).str.lower().to_numpy()
    reports = []
    for site in sites:
        column = site + '_grid_import'
        cumulative = pd.to_numeric(aligned[column], errors='coerce').to_numpy(dtype=float)
        marked = np.fromiter((column.lower() in item for item in markers), dtype=bool, count=len(markers))
        finite = np.isfinite(cumulative)
        difference = cumulative[1:] - cumulative[:-1]
        good = finite[1:] & finite[:-1] & ~marked[1:] & ~marked[:-1] & np.isfinite(difference) & (difference >= 0.)
        reconstructed = np.full(len(difference), np.nan)
        reconstructed[good] = difference[good]
        prepared_path = ART / 'prepared_final' / (site + '_2018.npz')
        prepared = np.load(prepared_path, allow_pickle=False)
        recovered = prepared['y'] * float(prepared['scale']) + prepared['centers']
        assert len(recovered) == len(issue_ns)
        np.testing.assert_array_equal(prepared['issue_utc_ns'], issue_ns)
        np.testing.assert_array_equal(prepared['native_available_utc_ns'], issue_ns + 3600 * 10**9)
        np.testing.assert_array_equal(np.isfinite(recovered), good)
        np.testing.assert_allclose(recovered[good], reconstructed[good], rtol=5e-12, atol=1e-12)
        reasons = {
            'missing_or_nonfinite_current_endpoint': ~finite[1:],
            'missing_or_nonfinite_previous_endpoint': ~finite[:-1],
            'publisher_imputed_current_endpoint': marked[1:],
            'publisher_imputed_previous_endpoint': marked[:-1],
            'negative_reset_increment': np.isfinite(difference) & (difference < 0.),
            'nonfinite_increment': ~np.isfinite(difference),
        }
        delta = np.abs(recovered[good] - reconstructed[good])
        reports.append(dict(site=site, native_unit='kWh', prepared_file_sha256=sha(prepared_path),
            original_cumulative_endpoints_used=len(cumulative), calendar_origins_including_warmup=len(issue_ns),
            warmup_calendar_origins=24, evaluated_calendar_origins=int(evaluation.sum()),
            valid_including_warmup=int(good.sum()), missing_including_warmup=int((~good).sum()),
            valid_evaluation_targets=int(np.sum(good & evaluation)), missing_evaluation_targets=int(np.sum(~good & evaluation)),
            exclusion_counts_evaluation={name: int(np.sum(mask & evaluation)) for name, mask in reasons.items()},
            exclusion_categories_may_overlap=True, exact_validity_mask_match=True, exact_utc_axis_match=True,
            exact_native_plus_one_hour_availability_match=True, no_target_imputation=True,
            maximum_absolute_native_reconstruction_error=float(delta.max()) if len(delta) else None,
            numeric_comparison_rtol=5e-12, numeric_comparison_atol=1e-12,
            validity_mask_sha256=array_sha(good), utc_axis_sha256=array_sha(issue_ns),
            reconstructed_native_array_sha256=array_sha(reconstructed), recovered_native_array_sha256=array_sha(recovered),
            byte_hashes_can_differ_due_to_residual_normalization_roundoff=True))
    assert not any(name in sys.modules for name in ('methods', 'external', 'twin_v12_frozen_v14'))
    report = dict(verified=True, created_utc=datetime.now(timezone.utc).isoformat(),
        scope='Independent target/mask/time reconstruction only; no forecasting, performance selection or tuning',
        method='Align original cumulative-meter endpoints on contiguous UTC hours, subtract adjacent raw values, exclude both missing/imputed endpoints and negative increments, compare with y*scale+centers from prepared final arrays.',
        runtime_imports=False, statistical_replication=False, source_csv_sha256=sha(RAW),
        audit_script_sha256=sha(__file__), source_rows_read_before_2019=nrows,
        protocol_lock_sha256=sha(ART / 'protocol_lock.json'), final_start_receipt_sha256=sha(ART / 'final/RUN_START.json'),
        lock_utc=lock['locked_utc'], final_start_utc=receipt['started_utc'], lock_precedes_final_access=True,
        final_preparation_manifest_sha256=sha(ART / 'prepared_final/PREPARATION.json'),
        native_availability_hours=1, simulated_policy_release_hours=[2, 8, 24],
        independent_households=2, sites_shared_with_market=True, numpy_version=np.__version__, pandas_version=pd.__version__,
        sites=reports)
    with (ART / 'INDEPENDENT_EXTERNAL_TARGET_RECONSTRUCTION.json').open('x') as handle:
        json.dump(report, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write('\n')
    print(json.dumps(dict(verified=True, sites=[{k: row[k] for k in ('site', 'valid_evaluation_targets',
        'missing_evaluation_targets', 'maximum_absolute_native_reconstruction_error', 'exact_validity_mask_match', 'exact_utc_axis_match')}
        for row in reports]), indent=2))


if __name__ == '__main__':
    main()
