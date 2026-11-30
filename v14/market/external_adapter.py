"""OPSD cumulative-meter adapter with untouched held-out target values."""
from __future__ import annotations
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
CONTRACT=json.loads((HERE/'external_contract.json').read_text())


def input_frame(path):
    path=Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=CONTRACT['csv_sha256']:
        raise ValueError('OPSD source digest mismatch')
    df=pd.read_csv(path)
    df['utc_timestamp']=pd.to_datetime(df.utc_timestamp,utc=True)
    if df.utc_timestamp.duplicated().any() or not df.utc_timestamp.is_monotonic_increasing:
        raise ValueError('nonunique or unordered original clocks')
    lo=pd.Timestamp(CONTRACT['start'])-pd.Timedelta(hours=25)
    hi=pd.Timestamp(CONTRACT['test_end'])
    df=df[(df.utc_timestamp>=lo)&(df.utc_timestamp<hi)].copy()
    grid=pd.date_range(lo,hi-pd.Timedelta(hours=1),freq='h')
    return df.set_index('utc_timestamp').reindex(grid).rename_axis('utc_timestamp').reset_index()


def increments(frame,column):
    if column not in frame:raise ValueError(f'expected source channel missing: {column}')
    value=pd.to_numeric(frame[column],errors='coerce')
    # Marker names are case-normalized because source metadata examples differ in case.
    marked=frame['interpolated'].fillna('').str.lower().str.contains(column.lower(),regex=False)
    clean=value.where(~marked)
    delta=clean.diff()
    good=clean.notna() & clean.shift(1).notna() & np.isfinite(delta) & (delta>=0.)
    return delta.where(good),good.to_numpy(bool)


def raw_site(frame,site):
    dates=frame.utc_timestamp;n=len(frame)
    measured,valid=increments(frame,site+'_grid_import')
    # Missing/imputed publisher values cannot become observed features.
    load=measured.ffill().to_numpy(float)
    auxiliaries=[]
    for suffix in CONTRACT['auxiliary_channels'][site]:
        if suffix is None:auxiliaries.append(np.zeros(n))
        else:auxiliaries.append(increments(frame,site+'_'+suffix)[0].ffill().to_numpy(float))
    aux=np.column_stack(auxiliaries)
    ori=np.arange(24,n)
    cs=np.r_[0.,np.cumsum(np.nan_to_num(load,nan=0.))]
    finite=np.r_[0,np.cumsum(np.isfinite(load))]
    hist24=(finite[ori]-finite[ori-24])==24
    feature_finite=hist24 & np.isfinite(aux[ori-1]).all(axis=1) & np.isfinite(aux[ori-7]).all(axis=1)
    valid_origin=valid[ori] & feature_finite & dates.iloc[ori].ge(pd.Timestamp(CONTRACT['start'])).to_numpy()
    ori=ori[valid_origin]
    past=lambda k:(cs[ori]-cs[ori-k])/k
    hour=dates.dt.hour.to_numpy();phase=2*np.pi*hour/24
    x=np.column_stack([np.log1p(load[ori-1]),np.log1p(load[ori-6]),np.log1p(load[ori-24]),
                        np.log1p(past(6)),np.log1p(past(24)),np.sin(phase[ori]),np.cos(phase[ori]),
                        (dates.dt.dayofweek.to_numpy()[ori]>=5).astype(float), (~valid[ori-1]).astype(float),aux[ori-1]])
    delayed=x.copy();delayed[:,-5:]=aux[ori-7]
    y=measured.to_numpy(float)[ori]
    cut1=int(dates.searchsorted(pd.Timestamp(CONTRACT['train_end'])))
    cut2=int(dates.searchsorted(pd.Timestamp(CONTRACT['dev_end'])))
    return dict(x=x,delayed=delayed,y=y,origins=ori,dates=dates,train_cut=cut1,dev_cut=cut2,
                valid_source_target=valid,valid_origins=valid_origin,source_rows=n,
                quality=dict(site=site,train_origins=int((ori<cut1).sum()),validation_origins=int(((ori>=cut1)&(ori<cut2)).sum()),
                             test_origins=int((ori>=cut2).sum()),invalid_source_target_rows=int((~valid).sum())))


def eligibility(path):
    frame=input_frame(path);rows=[]
    for site in CONTRACT['site_candidates']:
        raw=raw_site(frame,site);r=raw['quality'];m=CONTRACT['minimum_valid_origins_per_partition']
        r['eligible']=all(r[k]>=m for k in ('train_origins','validation_origins','test_origins'))
        rows.append(r)
    return dict(contract_sha256=hashlib.sha256((HERE/'external_contract.json').read_bytes()).hexdigest(),
                csv_sha256=CONTRACT['csv_sha256'],quality_only=True,target_descriptive_statistics_read=False,
                sites=rows,selected_sites=[r['site'] for r in rows if r['eligible']][:2])


def data_for_site(path,site,cfg):
    frame=input_frame(path);raw=raw_site(frame,site)
    x=raw['x'];delay=raw['delayed'];native=raw['y'];ori=raw['origins'];dates=raw['dates']
    tr=np.flatnonzero(ori<raw['train_cut']);dv=np.flatnonzero((ori>=raw['train_cut'])&(ori<raw['dev_cut']));te=np.flatnonzero(ori>=raw['dev_cut'])
    if min(len(tr),len(dv),len(te))<CONTRACT['minimum_valid_origins_per_partition']:
        raise ValueError('registered quality eligibility failed')
    xm=x[tr].mean(0);xs=np.maximum(x[tr].std(0),1e-6)
    normal=(x-xm)/xs;delayed=(delay-xm)/xs;missing=normal.copy();missing[:,9:14]=0.
    phase=ori%48;outage=(phase>=8)&(phase<24);recovery=normal.copy();recovery[outage,9:14]=0.
    nn=len(ori)
    views=np.stack([np.column_stack([normal,np.ones(nn),np.zeros(nn)]),
                    np.column_stack([delayed,np.ones(nn),np.ones(nn)]),
                    np.column_stack([missing,np.zeros(nn),np.full(nn,2.)]),
                    np.column_stack([recovery,(~outage).astype(float),2*outage])])
    target=np.column_stack([np.log1p(native),np.zeros(nn),np.zeros(nn)])
    ym=target[tr].mean(0);ys=np.maximum(target[tr].std(0),1e-6)
    assert views.shape[-1]==16 and np.isfinite(views).all()
    assert ori[tr[-1]] < raw['train_cut'] <= ori[dv[0]] and ori[dv[-1]]<raw['dev_cut']<=ori[te[0]]
    # Keep a five-origin purge beyond the one-hour horizon at outer boundaries.
    tr=tr[ori[tr]+cfg['horizon_purge']<ori[dv[0]]]
    dv=dv[ori[dv]+cfg['horizon_purge']<ori[te[0]]]
    metadata=dict(source='OPSD household_data 2020-04-15',site=site,physical_units='kWh',target='next-hour observed grid-import energy increment',
                  primary_metric='native_MAE_kWh',target_units='standardized_log1p_next_hour_kWh',
                  timezone='UTC',publication_archive_available=False,real_release_archive=False,
                  data_sha256=CONTRACT['csv_sha256'],quality=raw['quality'],
                  train_cutoff_timestamp=CONTRACT['train_end'],development_cutoff_timestamp=CONTRACT['dev_end'],
                  interpolated_targets=0,target_fill=False,causal_history_fill=True,source_grid_hours=raw['source_rows'],
                  source_feature_indices=list(range(9,14)),input_dimension=16,independent_households=1,
                  split_sizes=dict(train=len(tr),development=len(dv),test=len(te)))
    return dict(X=views,Y=(target-ym)/ys,train=tr,dev=dv,test=te,target_mean=ym,target_scale=ys,
                metadata=metadata,native=native,persistence=np.expm1(x[:,3]),origins=ori)

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('csv');args=ap.parse_args()
    print(json.dumps(eligibility(args.csv),indent=2))
