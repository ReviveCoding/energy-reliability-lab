"""New OPSD targets, frozen v10 predictor and uncompressed release clocks."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from methods import v12

HERE = Path(__file__).resolve().parent
CONTRACT = json.loads((HERE / 'external_contract.json').read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def meter_increment(frame, column):
    value = pd.to_numeric(frame[column], errors='coerce')
    marked = frame.interpolated.fillna('').str.lower().str.contains(column.lower(), regex=False)
    clean = value.where(~marked)
    delta = clean.diff()
    valid = clean.notna() & clean.shift(1).notna() & np.isfinite(delta) & (delta >= 0.)
    return delta.where(valid)


def frame_before(path, year_exclusive):
    """Read timestamps first, then only meter rows earlier than the allowed year."""
    if sha(path) != CONTRACT['csv_sha256']:
        raise ValueError('sealed OPSD hash mismatch')
    times = pd.to_datetime(pd.read_csv(path, usecols=['utc_timestamp']).utc_timestamp, utc=True)
    if times.duplicated().any() or not times.is_monotonic_increasing:
        raise ValueError('source clocks must be ordered and unique')
    cutoff = pd.Timestamp(f'{year_exclusive}-01-01', tz='UTC')
    nrows = int(times.searchsorted(cutoff))
    columns = ['utc_timestamp', 'interpolated'] + [s + '_grid_import' for s in CONTRACT['selected_sites']]
    frame = pd.read_csv(path, usecols=columns, nrows=nrows)
    frame.utc_timestamp = pd.to_datetime(frame.utc_timestamp, utc=True)
    assert frame.utc_timestamp.max() < cutoff
    lo = pd.Timestamp('2015-12-01', tz='UTC')
    frame = frame[frame.utc_timestamp >= lo].set_index('utc_timestamp')
    grid = pd.date_range(lo, cutoff - pd.Timedelta(hours=1), freq='h')
    return frame.reindex(grid).rename_axis('utc_timestamp')


def prepare(path, out, final=False, locked=False):
    if final and not locked:
        raise ValueError('held-out target access requires verified final lock')
    out = Path(out)
    meta_path = out / 'PREPARATION.json'
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if any(sha(out / name) != digest for name, digest in meta['files'].items()):
            raise ValueError('prepared track changed')
        return load(out)
    out.mkdir(parents=True, exist_ok=True)
    frame = frame_before(path, 2019 if final else 2018)
    rows = []
    evaluation_year = 2018 if final else 2017
    start = pd.Timestamp(f'{evaluation_year}-01-01', tz='UTC')
    stop = pd.Timestamp(f'{evaluation_year + 1}-01-01', tz='UTC')
    model_train_stop = pd.Timestamp('2017-01-01', tz='UTC') - pd.Timedelta(hours=624)
    train_start = pd.Timestamp('2016-01-01', tz='UTC')
    for site in CONTRACT['selected_sites']:
        target = meter_increment(frame, site + '_grid_import')
        x = v12.olddata.household_features(target)
        # Exactly the frozen v10 HGB feature implementation and hyperparameters.
        train = (target.index >= train_start) & (target.index < model_train_stop) & target.notna().to_numpy()
        if final:
            # Reuse the exact locked model bytes; final preparation does not fit.
            model_path = out.parent / 'prepared_development' / (site + '_2017_model.joblib')
            fitted = joblib.load(model_path)
        else:
            fitted = v12.olddata.model().fit(x[train], target.to_numpy()[train])
        start_i = int(target.index.get_loc(start)); stop_i = int(target.index.get_loc(stop - pd.Timedelta(hours=1))) + 1
        cstop = start_i - 24; cstart = cstop - 600
        cp = fitted.predict(x[cstart:cstop]); centers = fitted.predict(x[cstop:stop_i])
        errors = target.to_numpy()[cstart:cstop] - cp
        if np.isfinite(errors).sum() < 128:
            raise ValueError('insufficient predeclared residual calibration')
        bias = float(np.nanmedian(errors)); scale = max(float(np.nanstd(errors)), 1e-8)
        cal = (errors - bias) / scale
        centers = centers + bias
        y = (target.to_numpy()[cstop:stop_i] - centers) / scale
        name = site + '_' + str(evaluation_year)
        np.savez_compressed(out / (name + '.npz'), cal=cal, y=y, scale=np.asarray(scale), centers=centers,
                            issue_utc_ns=target.index[cstop:stop_i].asi8,
                            native_available_utc_ns=target.index[cstop:stop_i].asi8 + 3600 * 10**9)
        joblib.dump(fitted, out / (name + '_model.joblib'), compress=3)
        row = dict(condition=site, year=evaluation_year, source_sha256=CONTRACT['csv_sha256'],
                   license=CONTRACT['license'], unit='kWh', base_training_n=int(train.sum()),
                   base_training_start=str(train_start), base_training_stop_exclusive=str(model_train_stop),
                   calibration_start=str(target.index[cstart]), calibration_stop_exclusive=str(target.index[cstop]),
                   calibration_observed=int(np.isfinite(cal).sum()), scale=scale, bias=bias,
                   n_calendar_origins=len(y) - 24, n_observed=int(np.isfinite(y[24:]).sum()),
                   first_issue=str(start), stop_exclusive=str(stop), native_availability_hours=1,
                   simulated_release_hours=[2, 8, 24], oldest_usable_target_lag=24,
                   target_fill=False, clock_compression=False, publisher_interpolated_targets=False,
                   shared_sites_with_market=True, independent_households=2,
                   prepared_name=name, real_target=True, real_publication_revisions=False)
        (out / (name + '.json')).write_text(json.dumps(row, indent=2) + '\n')
        rows.append(row)
    files = {p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()}
    meta = dict(final=final, year=evaluation_year, target_read_upper_bound_exclusive=str(stop),
                heldout_read_before_lock=False, sites=rows, files=files)
    meta_path.write_text(json.dumps(meta, indent=2) + '\n')
    return load(out)


def load(out):
    cases = []
    for p in sorted(Path(out).glob('*.npz')):
        z = np.load(p); meta = json.loads(p.with_suffix('.json').read_text())
        cases.append(dict(track='external', condition=meta['condition'], cal=z['cal'], y=z['y'],
                          scale=float(z['scale']), centers=z['centers'], meta=meta))
    return cases
