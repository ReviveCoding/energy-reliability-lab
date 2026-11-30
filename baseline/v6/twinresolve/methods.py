"""v6 adds direct tail calibration; all pre-v6 expert dynamics stay fixed."""
from __future__ import annotations
import importlib.util
from pathlib import Path
import sys
import numpy as np
from scipy.special import softmax
from tails import TailCalibrator,make_features,geometry_matrix,frozen_record

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('twin_v5_readonly_v6',ROOT/'v5/twinresolve/methods.py')
v5=importlib.util.module_from_spec(spec);sys.modules[spec.name]=v5;spec.loader.exec_module(v5)
v4,v3,v2,original=v5.v4,v5.v3,v5.v2,v5.original
IssuedMixture,SignedLedger=v5.IssuedMixture,v5.SignedLedger


def specs_for(cfg):
    out={}
    for eta in cfg['mixture_etas']:
        tag=str(eta).replace('.','p')
        for family in ['score_joint','gradient_matured','gradient_gaussian','gradient_brier','gradient_geometry']:
            out[f'{family}_eta{tag}']=dict(family=family,eta=eta,tag=tag)
    return out


def run_stream(cal,cal_releases,y,releases,cfg,scale=1.,centers=None,keep=False):
    n,alpha=len(y),cfg['alpha'];experts=cfg['experts'];k=len(experts)
    policies={e:v3.Policy(e,cal,cfg) for e in experts}
    specs=specs_for(cfg);names=experts+['mix_uniform']+list(specs)
    bounds={name:np.empty((n,2)) for name in names}
    weights={name:np.empty((n,k)) for name in ['mix_uniform']+list(specs)}
    frozen={name:[] for name in specs};ledgers={name:SignedLedger(k) for name in specs}
    model=v4.FiltrationModel(cal,cal_releases,cfg['risk_window'])
    expert_model=original.MaturedRiskModel(cal,cal_releases,cfg['risk_window'])
    initial=policies[experts[0]]
    score_scale=max(1e-8,float(v2.interval_score(cal,-initial.left,initial.right,alpha).mean()))
    direct={(tag,kind,stage):TailCalibrator(kind,cfg) for tag in [str(e).replace('.','p') for e in cfg['mixture_etas']]
            for kind in ['brier','geometry'] for stage in range(3)}
    reference_records={};hints=[];common=[];issue_rows=[];weight_rows=[];event_rows=[]
    matured=0;max_error={name:0. for name in specs}

    def support_at(i):return -float(centers[i])/scale if centers is not None else None

    def hint(name,i,stage):
        s=specs[name];issue=frozen[name][i]
        mean,sigma=model.prior if stage==0 else model.predict('joint',stage,releases[i])
        support=support_at(i)
        if s['family']=='score_joint':
            value=v3.expected_interval_score(mean,sigma,issue.experts[:,0],issue.experts[:,1],alpha,support)
            tails=np.array([np.nan,np.nan])
        else:
            value,tails=v5.expected_mixture_gradient(issue,mean,sigma,support)
            features=make_features(issue,tails,mean,sigma,support)
            if s['family'] in ['gradient_brier','gradient_geometry']:
                kind=s['family'].removeprefix('gradient_')
                tails=direct[(s['tag'],kind,stage)].predict(*features)
                value=v5.gradient_from_tails(issue,tails)
            if s['family']=='gradient_gaussian':
                record=frozen_record(issue,features,score_scale)
                reference_records[(s['tag'],i,stage)]=record
                for kind in ['gaussian','brier','geometry']:
                    qt=tails.copy() if kind=='gaussian' else direct[(s['tag'],kind,stage)].predict(*features)
                    common.append((s['tag'],i,stage,kind,qt.copy(),record))
        hints.append((name,i,stage,value.copy(),tails.copy()))
        return value

    def replace(name,i,event,stage,value,clock):
        delta=ledgers[name].replace(i,event,stage,value)
        if keep and name in cfg['trace_methods']:
            event_rows.append(dict(clock=clock,issue_id=i,method=name,stage=stage,
                                   issued_lower=frozen[name][i].lower,issued_upper=frozen[name][i].upper,
                                   delta_l2=float(np.linalg.norm(delta)),ledger_error=ledgers[name].error()))

    for clock in range(n):
        for stage,lag in enumerate(cfg['release_lags'],1):
            i=clock-lag
            if i<0:continue
            if stage<3:
                coef,sigma=expert_model.params[stage-1]
                mean=float(coef[0]+coef[1]*releases[i,stage-1])
                for policy in policies.values():policy.early(i,stage,mean,sigma)
                for name,s in specs.items():
                    if s['family']!='gradient_matured':replace(name,i,(i,stage),stage+1,hint(name,i,stage),clock)
            else:
                final_y=float(y[i])
                for policy in policies.values():policy.final(i,final_y)
                for name,s in specs.items():
                    issue=frozen[name][i]
                    value=(v2.interval_score(final_y,issue.experts[:,0],issue.experts[:,1],alpha)
                           if s['family']=='score_joint' else v5.mixture_gradient(issue,final_y))
                    replace(name,i,(i,'final'),4,value,clock)
                for (tag,kind,st),learner in direct.items():
                    learner.append(reference_records.pop((tag,i,st)) if kind=='geometry' else reference_records[(tag,i,st)],
                                   final_y,i+lag,clock)
                model.append(final_y,releases[i],i+lag,clock)
                expert_model.append_matured(final_y,releases[i]);matured+=1
        if clock and clock%cfg['risk_refit_period']==0:model.fit();expert_model.fit()
        if clock and clock%cfg['tail_refit_period']==0:
            for learner in direct.values():learner.fit(clock)
        support=support_at(clock)
        for name,policy in policies.items():bounds[name][clock]=policy.issue(clock,support)
        b=np.array([bounds[e][clock] for e in experts]);w=np.full(k,1/k)
        bounds['mix_uniform'][clock],weights['mix_uniform'][clock]=w@b,w
        for name,s in specs.items():
            ledger=ledgers[name];rate=s['eta']/np.sqrt(1+matured)
            w=softmax(-rate*(ledger.total-ledger.total.mean())/score_scale)
            issue=IssuedMixture.freeze(clock,b,w,alpha);frozen[name].append(issue)
            bounds[name][clock]=[issue.lower,issue.upper];weights[name][clock]=w
            ledger.issue(clock)
            if s['family']!='gradient_matured':replace(name,clock,(clock,'prior'),1,hint(name,clock,0),clock)
            if clock%128==0:max_error[name]=max(max_error[name],ledger.error())
            if keep:weight_rows.append(dict(clock=clock,method=name,matured_count=matured,**dict(zip(experts,map(float,w)))))
        if keep:
            for name in names:issue_rows.append(dict(issue_id=clock,method=name,lower=float(bounds[name][clock,0]),
                upper=float(bounds[name][clock,1]),scale=scale,center=float(centers[clock]) if centers is not None else 0.))

    # All following Y use is retrospective; no issued output is modified.
    expert_scores=np.column_stack([v2.interval_score(y,bounds[e][:,0],bounds[e][:,1],alpha) for e in experts])
    finals={name:(expert_scores if s['family']=='score_joint' else
                   np.array([v5.mixture_gradient(issue,y[i]) for i,issue in enumerate(frozen[name])])) for name,s in specs.items()}
    stage_stats={}
    for name,i,stage,value,tails in hints:
        error=(value-finals[name][i])/score_scale;err=error-error.mean()
        st=stage_stats.setdefault((name,stage),[0.,0.,0])
        st[0]+=float(np.mean(err**2))
        if np.isfinite(tails).all():
            issue=frozen[name][i];z=np.array([y[i]<issue.lower,y[i]>issue.upper],float)
            st[1]+=float(np.mean((tails-z)**2))
        st[2]+=1
    stage_rows=[dict(method=name,stage=stage,hint_tangent_mse=a/c,
                    tail_mse=b/c if specs[name]['family']!='score_joint' else np.nan,n_hints=c)
                for (name,stage),(a,b,c) in stage_stats.items()]
    common_stats={}
    for tag,i,stage,kind,q,record in common:
        _,_,_,mat,lo,hi,_=record;z=np.array([y[i]<lo,y[i]>hi],float);e=q-z
        st=common_stats.setdefault((tag,stage,kind),[0.,0.,0])
        st[0]+=float(e@mat@e);st[1]+=float(np.mean(e**2));st[2]+=1
    common_rows=[dict(eta=float(tag.replace('p','.')),stage=stage,calibrator=kind,
                      common_tangent_mse=a/c,common_tail_mse=b/c,n_records=c)
                 for (tag,stage,kind),(a,b,c) in common_stats.items()]
    rows=[]
    for name in names:
        s=specs.get(name,{})
        row=dict(method=name,family=s.get('family','expert' if name in policies else 'fixed_weights'),eta=s.get('eta',np.nan))
        row.update(v3._metrics(y,bounds[name],alpha,scale,centers))
        row.update(ledger_error=0.,drained_ledger_error=0.,policy_ledger_error=0.,issued_interval_error=0.,jensen_violation=0.,
                   posterior_fit_count=model.fit_count,posterior_fit_rows=model.fit_rows,final_labels_used=matured,
                   score_scale=score_scale,tail_fit_calls=0,tail_training_rows=0,tail_optimizer_iterations=0,
                   tail_function_evaluations=0,tail_max_iteration_fits=0,hint_tangent_mse=np.nan)
        if name in policies:row['policy_ledger_error']=policies[name].ledger.accounting_error()
        if name in weights:
            own=v2.interval_score(y,bounds[name][:,0],bounds[name][:,1],alpha)
            row['jensen_violation']=float(max(0.,np.max(own-(weights[name]*expert_scores).sum(1))))
        if name in specs:
            ledger=ledgers[name];row['ledger_error']=max(max_error[name],ledger.error())
            row['issued_interval_error']=float(np.max(abs(bounds[name]-np.array([[z.lower,z.upper] for z in frozen[name]]))))
            for i in range(n):
                if ledger.stages[i]<4:ledger.replace(i,(i,'final'),4,finals[name][i])
            row['drained_ledger_error']=float(np.max(abs(ledger.total-finals[name].sum(0))))
            stats=[r for r in stage_rows if r['method']==name];count=sum(r['n_hints'] for r in stats)
            if count:row['hint_tangent_mse']=sum(r['hint_tangent_mse']*r['n_hints'] for r in stats)/count
            if s['family'] in ['gradient_brier','gradient_geometry']:
                learners=[direct[(s['tag'],s['family'].removeprefix('gradient_'),st)] for st in range(3)]
                for col,attr in [('tail_fit_calls','fit_calls'),('tail_training_rows','fit_rows'),
                                 ('tail_optimizer_iterations','optimizer_iterations'),('tail_function_evaluations','function_evaluations'),
                                 ('tail_max_iteration_fits','max_iteration_fits')]:row[col]=sum(getattr(l,attr) for l in learners)
        rows.append(row)
    fitting=[]
    for (tag,kind,stage),learner in direct.items():
        fitting.extend(dict(eta=float(tag.replace('p','.')),calibrator=kind,stage=stage,**row) for row in learner.fit_log)
    return rows,stage_rows,common_rows,issue_rows,weight_rows,event_rows,fitting,bounds
