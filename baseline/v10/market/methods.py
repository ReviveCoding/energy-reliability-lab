"""Separate current-evidence eligibility from temporal-prior strength selection.

The normalization factorial separates state probability from the number and
concentration of observed origins. Neither normalized counts nor block SE are
claimed to be an independent effective sample size or a risk certificate.
"""
from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,importlib.util
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent;LAB=HERE.parents[1]
spec=importlib.util.spec_from_file_location('market_v9_frozen_for_v10',LAB/'v9/market/methods.py')
v9=importlib.util.module_from_spec(spec);sys.modules[spec.name]=v9;spec.loader.exec_module(v9)
legacy,old=v9.legacy,v9.old
ARMS={'gate_e0_mass':(False,False),'gate_e0_information':(False,True),
      'gate_e1_mass':(True,False),'gate_e1_information':(True,True)}


def household_data(path,fold,cfg):
    df=pd.read_csv(path);dates=pd.to_datetime(df.DateTime)
    assert dates.is_monotonic_increasing and not dates.duplicated().any()
    assert (dates.diff().dropna()==pd.Timedelta(minutes=10)).all()
    lo=pd.Timestamp(fold['start']);end=pd.Timestamp(fold['test_end'])
    df=df[(dates>=lo)&(dates<end)].reset_index(drop=True);dates=pd.to_datetime(df.DateTime)
    n=len(df);h=cfg['horizon_steps']
    train_cut=int(dates.searchsorted(pd.Timestamp(fold['train_end'])))
    dev_cut=int(dates.searchsorted(pd.Timestamp(fold['dev_end'])))
    cols=['Global_reactive_power','Voltage','Sub_metering_1','Sub_metering_2','Sub_metering_3']
    # Forward fill only. No backfill, interpolation, or test-fitted mean.
    load=df.Global_active_power.ffill().to_numpy(float)
    aux=df[cols].ffill().to_numpy(float)
    origins=np.arange(144,n-h+1)
    complete=(df.Global_active_power_count.to_numpy()==10)
    cs=np.r_[0,np.cumsum(complete.astype(int))]
    valid=(cs[origins+h]-cs[origins])==h
    features_finite=np.isfinite(load[origins-144])&np.all(np.isfinite(aux[origins-7]),axis=1)
    origins=origins[valid&features_finite]
    # Cumulative sums use ffilled histories, but evaluation outcomes are drawn
    # only from six fully observed bins by the predeclared mask above.
    cs=np.r_[0.,np.cumsum(np.nan_to_num(load,nan=0.))]
    past=lambda k:(cs[origins]-cs[origins-k])/k
    native=(cs[origins+h]-cs[origins])/h
    phase=2*np.pi*(dates.dt.hour.to_numpy()+dates.dt.minute.to_numpy()/60)/24
    miss=(df.Global_active_power_count.to_numpy()<10).astype(float)
    features=np.column_stack([np.log1p(load[origins-1]),np.log1p(load[origins-6]),np.log1p(load[origins-144]),
        np.log1p(past(6)),np.log1p(past(24)),np.sin(phase[origins]),np.cos(phase[origins]),
        (dates.dt.dayofweek.to_numpy()[origins]>=5).astype(float),miss[origins-1],aux[origins-1]])
    delayed=features.copy();delayed[:,-5:]=aux[origins-7]
    targets=np.column_stack([np.log1p(native),np.zeros(len(native)),np.zeros(len(native))])
    data=old.construct_market_data(features,delayed,list(range(9,14)),targets,origins,train_cut,dev_cut,cfg,
        native=native,persistence=past(6),dates=dates)
    data['metadata'].update(source='UCI235 Individual Household Electric Power Consumption',fold=fold['name'],
        physical_units='kW',target='mean of next6 fully-observed10-minute mean active-power bins',
        target_units='standardized_log1p_next_hour_mean_kW',timezone='source local timestamp; no conversion',
        auxiliary_sensor_contract='past reactive power, voltage, and3submeters; fresh t-1,delayed t-7,unavailable train mean',
        meter_contract='past active power available at t-1; feature gaps causally forward-filled',
        target_missingness_contract='exclude origins with any incomplete target bin; no target interpolation',
        complete_case_evaluation=True,excluded_origins=int(n-h+1-144-len(origins)),
        external_to_v1_v9=True,independent_households=1,real_release_archive=False)
    return data


def gate(B,d,state,y,index,cfg,prior,eligibility,information):
    index=np.asarray(index,int);b=B[:,index];dd=d[:,index];ss=state[:,index];yy=y[index]
    w=np.asarray(cfg['path_probabilities'])[:,None];gammas=np.zeros(3);logs=[];curves=[]
    for s in range(3):
        mask=ss==s;den=(w*mask).sum(0);mass=float(den.sum())
        origin_count=float(mass*mass/np.square(den).sum()) if mass>0 else 0.
        support=int(np.count_nonzero(den));scale=float((w*mask*abs(dd)).sum()/mass) if mass>0 else 0.
        divisor=origin_count if information else mass
        alpha=cfg['gate_prior_origins']*scale/divisor if divisor>0 else 0.
        options=[]
        for gamma in cfg['gamma_grid']:
            delta=abs(legacy.clipped(b+gamma*dd,'Wh_mae')-yy)-abs(legacy.clipped(b,'Wh_mae')-yy)
            num=(w*mask*delta).sum(0);mean=float(num.sum()/mass) if mass>0 else 0.
            influence=(num-mean*den)/max(float(den.mean()),1e-15)
            blocks=np.array([influence[i:i+cfg['moment_block_size']].mean() for i in range(0,len(influence),cfg['moment_block_size'])])
            se=float(blocks.std(ddof=1)/np.sqrt(len(blocks))) if len(blocks)>1 else 0.
            evidence=mean+cfg['moment_se_multiplier']*se
            # Eligibility is a separate feasible set. Zero is always feasible.
            allowed=gamma==0 or not eligibility or evidence < -cfg['eligibility_tolerance']
            penalty=alpha*(gamma-prior[s])**2;score=evidence+penalty
            if allowed:options.append((score,gamma,mean,se,evidence,penalty))
            curves.append(dict(state=s,state_name=v9.STATE_NAMES[s],gamma=gamma,raw_difference=mean,block_se=se,
                current_evidence_score=evidence,eligible=allowed,prior_penalty=penalty,total_score=score))
        selected,g,mean,se,evidence,penalty=min(options);gammas[s]=g
        assert g==0 or not eligibility or evidence < -cfg['eligibility_tolerance']
        logs.append(dict(state=s,state_name=v9.STATE_NAMES[s],gamma=g,prior_gamma=float(prior[s]),
            weighted_origin_mass=mass,weight_normalized_origin_count=origin_count,origin_support=support,
            block_count=len(blocks),independent_ess_claimed=False,prior_coefficient=alpha,
            selected_raw_difference=mean,selected_block_se=se,current_evidence_score=evidence,
            selected_prior_penalty=penalty,selected_score=selected,gamma_zero_score=alpha*float(prior[s])**2,
            eligibility_enforced=eligibility,normalization_information=information,risk_certificate=False))
    return gammas,logs,curves


def make_decisions(rr,d,state,y,select,gate_index,cfg):
    prior,_=legacy.objective_gamma(rr,d,state,y,select,cfg['path_probabilities'],'Wh_mae')
    legacy_gamma=legacy.fit_gamma(rr,d,state,y,gate_index,cfg,'Wh_mae')
    methods={'ridge':(rr.copy(),np.zeros(3)),
        'legacy_gate':(legacy.clipped(rr+legacy_gamma[state]*d,'Wh_mae'),legacy_gamma)}
    logs=[];curves=[]
    for name,(eligibility,information) in ARMS.items():
        g,log,curve=gate(rr,d,state,y,gate_index,cfg,prior,eligibility,information)
        methods[name]=(legacy.clipped(rr+g[state]*d,'Wh_mae'),g)
        logs.extend(dict(method=name,**r) for r in log);curves.extend(dict(method=name,**r) for r in curve)
    # This equality anchors the 2x2 to the exact v9 prior implementation.
    original,_=v9.grid_gamma(rr,d,state,y,gate_index,cfg,'Wh_mae',True,True,prior)
    np.testing.assert_array_equal(original,methods['gate_e0_mass'][1])
    return methods,logs,curves


def study(data,cfg,seed,offset,dataset,fold,zone=0):
    bank=v9.fit_bank(data,cfg,seed,offset)
    rr,y,pool,j,selection=v9.direction_bank(data,bank,cfg,'Wh_mae');direction=pool[j]['direction']
    bank_hash=v9.digest(rr,*[p['direction'] for p in pool])
    methods,logs,curves=make_decisions(rr,direction,bank['state'],y,bank['select'],bank['gate'],cfg)
    decision_hash={name:v9.digest(g) for name,(_,g) in methods.items()}
    label=dict(dataset=dataset,fold=fold,zone=zone,seed=seed,objective='native_mae')
    rows,states=v9.evaluate(data,bank,methods,y,cfg,'Wh_mae',label)
    for r in rows:r.update(bank_sha256=bank_hash,decision_sha256=decision_hash[r['method']])
    # Hindsight diagnostic computed only after every deployable prediction is fixed.
    oracle=[legacy.evaluation_oracle(rr,p['direction'],bank['state'],y,bank['test'],cfg['path_probabilities'],'Wh_mae')[0] for p in pool]
    diagnostics=[label|dict(method=r['method'],pool_oracle=min(oracle),selected_direction_oracle=oracle[j],
        selector_gap=oracle[j]-min(oracle),gate_gap=r['primary_loss']-oracle[j],evaluation_only=True) for r in rows]
    assert decision_hash=={name:v9.digest(g) for name,(_,g) in methods.items()}
    return dict(rows=rows,state_rows=states,gate_rows=[label|r for r in logs],gate_curve=[label|r for r in curves],
        diagnostics=diagnostics,decisions=[label|selection|dict(bank_sha256=bank_hash,decision_sha256=decision_hash,
            metadata=data['metadata'],all_decisions_before_test=True,fixed_direction_across_arms=True,
            legacy_prior_identity=True,test_labels_for_decisions=0)],
        costs=[label|dict(warmup_updates=max(cfg['warmup_checkpoints']),candidate_count=len(pool),ridge_solves=len(cfg['ridge_penalties']),
            additional_gate_neural_updates=0,gate_labels=len(bank['gate']),test_labels_for_decisions=0)])
