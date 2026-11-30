"""Bounded OPSD numeric reads, original clocks and causal hourly features."""
from __future__ import annotations
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = json.loads((ROOT/'config/v15_external_contract.json').read_text())
AUXILIARY = {
    'DE_KN_residential3': ['circulation_pump', 'dishwasher', 'freezer', 'pv', 'refrigerator'],
    'DE_KN_residential4': ['dishwasher', 'ev', 'freezer', 'heat_pump', 'pv'],
}
INNER_TRAIN_STOP = '2016-04-01T00:00:00Z'


def phase_boundaries(phase):
    if phase in ('debug', 'development', 'selection'):
        return dict(train_stop=INNER_TRAIN_STOP, gate_stop=CONTRACT['development_start'],
                    evaluation_start=CONTRACT['development_start'], stop=CONTRACT['development_stop'])
    if phase == 'final':
        return dict(train_stop=CONTRACT['train_stop'], gate_stop=CONTRACT['final_start'],
                    evaluation_start=CONTRACT['final_start'], stop=CONTRACT['final_stop'])
    raise ValueError('unregistered phase')


def input_frame(path, site, phase, allow_final=False):
    if site not in CONTRACT['selected_sites']:
        raise ValueError('unregistered household')
    if phase == 'final' and not allow_final:
        raise RuntimeError('2017 final target access requires locked-final permission')
    bounds = phase_boundaries(phase)
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != CONTRACT['csv_sha256']:
        raise ValueError('OPSD source digest mismatch')
    # Scan only the timestamp column first. nrows then prevents even numerical
    # parsing of forbidden future target values during development/selection.
    dates = pd.to_datetime(pd.read_csv(path, usecols=['utc_timestamp']).utc_timestamp, utc=True)
    if dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError('nonunique or unordered source clocks')
    stop = pd.Timestamp(bounds['stop'])
    numeric_rows = int(dates.searchsorted(stop))
    cols = ['utc_timestamp', 'interpolated', site+'_grid_import'] + [site+'_'+s for s in AUXILIARY[site]]
    df = pd.read_csv(path, usecols=cols, nrows=numeric_rows)
    df['utc_timestamp'] = pd.to_datetime(df.utc_timestamp, utc=True)
    if len(df) and df.utc_timestamp.max() >= stop:
        raise AssertionError('numeric read crossed the registered phase boundary')
    lo = pd.Timestamp(CONTRACT['train_start']) - pd.Timedelta(hours=25)
    df = df[(df.utc_timestamp >= lo) & (df.utc_timestamp < stop)].copy()
    grid = pd.date_range(lo, stop-pd.Timedelta(hours=1), freq='h')
    return df.set_index('utc_timestamp').reindex(grid).rename_axis('utc_timestamp').reset_index()


def increments(frame, column):
    if column not in frame:
        raise ValueError('expected cumulative meter missing: '+column)
    value = pd.to_numeric(frame[column], errors='coerce')
    marked = frame['interpolated'].fillna('').str.lower().str.contains(column.lower(), regex=False)
    clean = value.where(~marked)
    delta = clean.diff()
    good = clean.notna() & clean.shift(1).notna() & np.isfinite(delta) & (delta >= 0.)
    return delta.where(good), good.to_numpy(bool)


def raw_site(frame, site, phase):
    dates = frame.utc_timestamp
    n = len(frame)
    measured, valid = increments(frame, site+'_grid_import')
    load = measured.ffill().to_numpy(float)
    aux = np.column_stack([increments(frame, site+'_'+suffix)[0].ffill().to_numpy(float)
                           for suffix in AUXILIARY[site]])
    ori = np.arange(24, n)
    cs = np.r_[0., np.cumsum(np.nan_to_num(load, nan=0.))]
    finite = np.r_[0, np.cumsum(np.isfinite(load))]
    hist24 = finite[ori] - finite[ori-24] == 24
    feature_finite = hist24 & np.isfinite(aux[ori-1]).all(axis=1) & np.isfinite(aux[ori-7]).all(axis=1)
    allowed = dates.iloc[ori].ge(pd.Timestamp(CONTRACT['train_start'])).to_numpy()
    valid_origin = valid[ori] & feature_finite & allowed
    ori = ori[valid_origin]
    past = lambda k: (cs[ori] - cs[ori-k]) / k
    day_phase = 2*np.pi*dates.dt.hour.to_numpy()/24
    x = np.column_stack([np.log1p(load[ori-1]), np.log1p(load[ori-6]), np.log1p(load[ori-24]),
                         np.log1p(past(6)), np.log1p(past(24)), np.sin(day_phase[ori]),
                         np.cos(day_phase[ori]), (dates.dt.dayofweek.to_numpy()[ori] >= 5).astype(float),
                         (~valid[ori-1]).astype(float), aux[ori-1]])
    delayed = x.copy()
    delayed[:, -5:] = aux[ori-7]
    bounds = phase_boundaries(phase)
    cut1 = int(dates.searchsorted(pd.Timestamp(bounds['train_stop'])))
    cut2 = int(dates.searchsorted(pd.Timestamp(bounds['gate_stop'])))
    quality = dict(site=site, phase=phase, train_feature_origins=int((ori < cut1).sum()),
                   gate_feature_origins=int(((ori >= cut1) & (ori < cut2)).sum()),
                   evaluation_feature_origins=int((ori >= cut2).sum()),
                   evaluation_valid_targets=int(valid[cut2:].sum()),
                   source_grid_hours=n, native_interval_hours=1.)
    return dict(x=x, delayed=delayed, y=measured.to_numpy(float)[ori], origins=ori, dates=dates,
                train_cut=cut1, gate_cut=cut2, valid_source_target=valid, quality=quality)


def data_for_site(path, site, cfg, phase, allow_final=False):
    frame = input_frame(path, site, phase, allow_final)
    raw = raw_site(frame, site, phase)
    x, delay, native, ori = (raw[k] for k in ('x', 'delayed', 'y', 'origins'))
    tr = np.flatnonzero(ori < raw['train_cut'])
    dv = np.flatnonzero((ori >= raw['train_cut']) & (ori < raw['gate_cut']))
    te = np.flatnonzero(ori >= raw['gate_cut'])
    # These operational minima protect the inherited multi-stage fitting code;
    # they are not a new household selection rule and cannot select substitutes.
    if len(tr) < 128 or len(dv) < 256 or len(te) < 1000:
        raise ValueError('registered calendar lacks sufficient feature-valid origins for inherited fitting')
    xm, xs = x[tr].mean(0), np.maximum(x[tr].std(0), 1e-6)
    normal, delayed = (x-xm)/xs, (delay-xm)/xs
    missing = normal.copy()
    missing[:, 9:14] = 0.
    hour_phase = ori % 48
    outage = (hour_phase >= 8) & (hour_phase < 24)
    recovery = normal.copy()
    recovery[outage, 9:14] = 0.
    nn = len(ori)
    views = np.stack([np.column_stack([normal, np.ones(nn), np.zeros(nn)]),
                      np.column_stack([delayed, np.ones(nn), np.ones(nn)]),
                      np.column_stack([missing, np.zeros(nn), np.full(nn, 2.)]),
                      np.column_stack([recovery, (~outage).astype(float), 2*outage])])
    target = np.column_stack([np.log1p(native), np.zeros(nn), np.zeros(nn)])
    ym, ys = target[tr].mean(0), np.maximum(target[tr].std(0), 1e-6)
    tr = tr[ori[tr] + cfg['horizon_purge'] < ori[dv[0]]]
    dv = dv[ori[dv] + cfg['horizon_purge'] < ori[te[0]]]
    if views.shape[-1] != 16 or not np.isfinite(views).all():
        raise AssertionError('information budget or finite-feature contract failed')
    bounds = phase_boundaries(phase)
    metadata = dict(source=CONTRACT['source'], site=site, physical_units='kWh',
                    target='next-hour observed grid-import energy increment',
                    target_units='standardized_log1p_next_hour_kWh', primary_metric='native_MAE_kWh',
                    timezone='UTC', publication_archive_available=False, real_release_archive=False,
                    availability_paths='imposed experiment, not provider outage observations',
                    data_sha256=CONTRACT['csv_sha256'], quality=raw['quality'], phase=phase,
                    train_cutoff_timestamp=bounds['train_stop'], development_cutoff_timestamp=bounds['gate_stop'],
                    numeric_read_upper_bound_exclusive=bounds['stop'], auxiliary_channels=AUXILIARY[site],
                    interpolated_targets=0, target_fill=False, causal_history_fill=True,
                    source_feature_indices=list(range(9, 14)), input_dimension=16,
                    independent_households=1, native_interval_hours=1.,
                    split_sizes=dict(train=len(tr), development=len(dv), test=len(te)),
                    first_evaluation_timestamp=str(raw['dates'].iloc[ori[te[0]]]),
                    last_evaluation_timestamp=str(raw['dates'].iloc[ori[te[-1]]]))
    return dict(X=views, Y=(target-ym)/ys, train=tr, dev=dv, test=te, target_mean=ym, target_scale=ys,
                metadata=metadata, native=native, persistence=np.expm1(x[:, 3]), origins=ori)
