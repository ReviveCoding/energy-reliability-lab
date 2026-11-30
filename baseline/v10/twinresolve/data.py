"""Causal hourly targets; Tetouan development and new household validation."""
from pathlib import Path
import hashlib,json,zipfile
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from bridge import ROOT, external9

HERE=Path(__file__).resolve().parent

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def model():
    return HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,
        l2_regularization=1,learning_rate=.08,random_state=0)

def save_track(name,cal,y,scale,centers,meta,fitted,out):
    out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out/(name+'.npz'),cal=cal,y=y,scale=np.array(scale),centers=centers)
    joblib.dump(fitted,out/(name+'_base_model.joblib'),compress=3)
    (out/(name+'.json')).write_text(json.dumps(meta,indent=2)+'\n')

def prepare_tetouan(cfg,out):
    path=ROOT/'v9/external_data/tetouan_power_consumption.csv'
    df=pd.read_csv(path);times=pd.to_datetime(df.DateTime)
    weather=df[['Temperature','Humidity','Wind Speed','general diffuse flows','diffuse flows']].to_numpy(float)
    for zone,col in enumerate([c for c in df if c.startswith('Zone ')],1):
        raw=df[col].to_numpy(float)
        x,target,orig,cutoffs=external9.features(raw,weather,times,24)
        split=int(.5*len(x));start=int(.7*len(x));cstop=start-24;cstart=cstop-cfg['external_calibration_n']
        stop=start+cfg['external_test_n'];fitted=model().fit(x[:split],target[:split])
        cp=fitted.predict(x[cstart:cstop]);sp=fitted.predict(x[cstop:stop])
        e=target[cstart:cstop]-cp;bias=float(np.median(e));scale=float(e.std())
        cal=(e-bias)/scale;y=(target[cstop:stop]-sp-bias)/scale
        meta=dict(track='development_external',condition=f'tetouan_zone{zone}',zone=zone,
            source_file=str(path),source_sha256=sha(path),unit='source_power_units_unspecified_by_UCI',
            base_training_origins=split,calibration_origins=len(cal),warmup_origins=24,
            evaluation_origins=cfg['external_test_n'],calibration_last_origin_time=str(times.iloc[orig[cstop-1]]),
            test_start_time=str(times.iloc[orig[start]]),test_end_time=str(times.iloc[orig[stop-1]+5]),
            scale=scale,bias=bias,power_feature_maturity_lag=24,
            exogenous='calendar and previous ten-minute weather measurements, assumed immediately observable',
            project_prior_exposure=True,used_only_for_development=True,releases_simulated=True)
        save_track(meta['condition'],cal,y,scale,sp+bias,meta,fitted,out)

def household_hourly(path):
    with zipfile.ZipFile(path) as z:
        with z.open('household_power_consumption.txt') as f:
            df=pd.read_csv(f,sep=';',usecols=['Date','Time','Global_active_power'],na_values=['?'])
    time=pd.to_datetime(df.Date+' '+df.Time,format='%d/%m/%Y %H:%M:%S')
    if time.duplicated().any() or not time.is_monotonic_increasing:raise ValueError('invalid original timestamp order')
    s=pd.Series(pd.to_numeric(df.Global_active_power,errors='raise').to_numpy(),index=time)
    grouped=s.resample('1h').agg(['mean','count'])
    target=grouped['mean'].where(grouped['count']==60)
    return target,dict(original_rows=len(df),missing_minute_rows=int(s.isna().sum()),
        first_timestamp=str(time.iloc[0]),last_timestamp=str(time.iloc[-1]),
        missing_or_incomplete_hourly_targets=int(target.isna().sum()),hourly_origins=len(target))

def household_features(target):
    # Hourly target at j covers [j,j+1h); its final is available at j+24h.
    # Shift operations preserve missing hours rather than compressing delay.
    x=pd.DataFrame(index=target.index)
    for lag in [24,25,26,30,36,48,72,168]:x[f'lag_{lag}']=target.shift(lag)
    matured=target.shift(24)
    for window in [6,24,168]:
        x[f'mean_{window}']=matured.rolling(window,min_periods=1).mean()
        x[f'std_{window}']=matured.rolling(window,min_periods=2).std()
        x[f'n_{window}']=matured.rolling(window,min_periods=1).count()
    hour=target.index.hour.to_numpy();weekday=target.index.dayofweek.to_numpy();day=target.index.dayofyear.to_numpy()
    for label,value,period in [('hour',hour,24),('weekday',weekday,7),('annual',day,365.25)]:
        x[label+'_sin']=np.sin(2*np.pi*value/period);x[label+'_cos']=np.cos(2*np.pi*value/period)
    return x.to_numpy(float)

def prepare_household(cfg,out):
    path=ROOT/cfg['household_source_relative']
    assert sha(path)==cfg['household_source_sha256']
    target,rawmeta=household_hourly(path);x=household_features(target)
    for block in cfg['household_blocks']:
        start=int(target.index.get_loc(pd.Timestamp(block['start'])));stop=start+cfg['external_test_n']
        cstop=start-24;cstart=cstop-cfg['external_calibration_n']
        train=(target.index>=pd.Timestamp(block['train_start']))&(target.index<pd.Timestamp(block['train_stop']))&target.notna().to_numpy()
        assert np.flatnonzero(train).max()<cstart
        fitted=model().fit(x[train],target.to_numpy()[train])
        cp=fitted.predict(x[cstart:cstop]);sp=fitted.predict(x[cstop:stop])
        e=target.to_numpy()[cstart:cstop]-cp;bias=float(np.nanmedian(e));scale=max(1e-8,float(np.nanstd(e)))
        cal=(e-bias)/scale;y=(target.to_numpy()[cstop:stop]-sp-bias)/scale
        meta=dict(track='external',condition=block['name'],source_file=str(path),source_sha256=sha(path),
            source_url=cfg['household_source_url'],unit='kW',target='mean of the 60 complete minute-averaged active power readings in the coming hour',
            location='one household in Sceaux, France',timezone='naive source-local calendar; no timezone or DST conversion',
            base_training_start=block['train_start'],base_training_stop_exclusive=block['train_stop'],base_training_origins=int(train.sum()),
            calibration_origins=len(cal),calibration_observed=int(np.isfinite(cal).sum()),warmup_origins=24,
            evaluation_calendar_origins=cfg['external_test_n'],evaluation_observed=int(np.isfinite(y[24:]).sum()),
            calibration_last_origin_time=str(target.index[cstop-1]),test_start_time=str(target.index[start]),
            test_end_exclusive=str(target.index[stop]),scale=scale,bias=bias,power_feature_maturity_lag=24,
            exogenous='calendar only; no weather or other electrical sensors',releases_simulated=True,
            missing_rule='incomplete hourly target is missing; preserve clock, skip its measurement and final score; no future interpolation',**rawmeta)
        save_track(block['name'],cal,y,scale,sp+bias,meta,fitted,out)

def load_tracks(out):
    tracks=[]
    for p in sorted(Path(out).glob('*.npz')):
        z=np.load(p);meta=json.loads(p.with_suffix('.json').read_text())
        tracks.append(dict(condition=p.stem,cal=z['cal'],y=z['y'],scale=float(z['scale']),centers=z['centers'],meta=meta))
    return tracks
