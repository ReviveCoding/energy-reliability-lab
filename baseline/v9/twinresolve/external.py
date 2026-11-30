"""First-use external Tetouan tracks; target is mean next-hour source power."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor


def features(y,weather,times,delay):
    """Power inputs only from fully matured hourly targets; weather is immediate.

    At origin row i, target i-6*delay has matured and ends at
    i-6*delay+5. The exclusive power cutoff is therefore i-6*(delay-1).
    """
    xs=[];ys=[];orig=[];cutoffs=[]
    for i in range(144+6*(delay-1),len(y)-5,6):
        end=i-6*(delay-1);prev=y[end-144:end]
        hour=times.iloc[i].hour+times.iloc[i].minute/60
        row=[y[end-k] for k in [1,2,3,6,12,24,72,144]]
        row += [prev[-6:].mean(),prev[-24:].mean(),prev.mean(),prev.std(),
                np.sin(2*np.pi*hour/24),np.cos(2*np.pi*hour/24),
                np.sin(2*np.pi*times.iloc[i].dayofweek/7),np.cos(2*np.pi*times.iloc[i].dayofweek/7)]
        row += list(weather[i-1]);xs.append(row);ys.append(y[i:i+6].mean());orig.append(i);cutoffs.append(end)
    return np.asarray(xs),np.asarray(ys),np.asarray(orig),np.asarray(cutoffs)


def prepare(path,cfg):
    df=pd.read_csv(path);times=pd.to_datetime(df.DateTime)
    assert not df.isna().any().any()
    assert times.is_monotonic_increasing and not times.duplicated().any()
    weather=df[['Temperature','Humidity','Wind Speed','general diffuse flows','diffuse flows']].to_numpy(float)
    targets=[c for c in df if c.startswith('Zone ')]
    tracks=[]
    for zone,col in enumerate(targets,1):
        y=df[col].to_numpy(float)
        x,target,orig,cutoffs=features(y,weather,times,cfg['release_lags'][-1])
        split=int(.5*len(x));test_start=int(.7*len(x));cal_stop=test_start-24
        cal_start=max(split,cal_stop-cfg['external_calibration_n'])
        stop=min(len(x),test_start+cfg['external_test_n'])
        model=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,l2_regularization=1,learning_rate=.08,random_state=0)
        model.fit(x[:split],target[:split])
        cp=model.predict(x[cal_start:cal_stop]);tp=model.predict(x[test_start:stop])
        ce=target[cal_start:cal_stop]-cp;bias=float(np.median(ce));scale=max(1e-8,float(ce.std()))
        cal=(ce-bias)/scale;test=(target[test_start:stop]-tp-bias)/scale
        meta={'zone':zone,'rows':len(df),'origins':len(x),'training_origins':split,'calibration_origins':len(cal),
            'test_origins':len(test),'calibration_end_time':str(times.iloc[orig[cal_stop-1]+5]),
            'test_start_time':str(times.iloc[orig[test_start]]),'test_end_time':str(times.iloc[orig[stop-1]+5]),
            'maturity_purge_origins':24,'target':'mean of next six ten-minute source power readings',
            'power_feature_contract':'all target-derived lag and rolling features use only fully matured targets at lag24',
            'power_cutoff_first_test_exclusive':int(cutoffs[test_start]),
            'exogenous_feature_contract':'calendar and previous ten-minute weather measurements are immediately observable',
            'unit':'source_power_units_unspecified_by_UCI','scale':scale,'bias':bias,
            'base_mae':float(np.mean(np.abs(target[test_start:stop]-tp-bias))),
            'measured_targets':True,'releases_simulated':True,'new_external_dataset':True}
        tracks.append((f'tetouan_zone{zone}',cal,test,scale,tp+bias,meta))
    return tracks
