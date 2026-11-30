from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys
sys.dont_write_bytecode=True
import unittest,json,copy,io
import numpy as np
from methods import HERE,v11,actual_gain,row_receipt,anchored_monitor,monitor_schedule,frozen_eligibility,veto_choice,learner_config
from analysis import read_csv,completeness

def fixture():
    c=json.loads((HERE/'protocol.json').read_text());H,K=128,24;shape=(3,H,1,K);n=int(np.prod(shape))
    ix=np.indices(shape);state=ix[0].ravel();case=ix[3].ravel();cutoff=case.astype(float)
    meta=dict(shape=shape,state=state,group=4*state+case//6,base_score=np.full((2,n),.5),
        age=np.full(n,9.),channel_x=np.zeros((n,6)),sensitivity=np.ones(n),query_gain=np.ones((2,n)),
        query_mean=np.zeros((2,n)),eligible=np.ones((2,n),bool),priority=np.arange(n))
    qd=dict(readings=[np.full(shape,.1),np.full(shape,.2)],cutoff=cutoff,target=cutoff+6,
        arrival=np.stack([cutoff+.25,cutoff+.75]),deadline=cutoff+1)
    y=np.full((H,1,K),.4);base=np.zeros(shape);rows=[]
    for state0 in (1,2):
      for h in range(8):
       for g in range(4*state0,4*state0+4):
        r=dict(state=state0,group=g,household_id='initial_'+str(h),fitted_actual_gain=.1,base_score=.5)
        r.update({f'x{j}':v for j,v in enumerate([1.,.5,0.,0.,0.,.5])});rows.append(r)
    receipt=dict(total_upfront_cost=192.,deployment_launch_clock=1.)
    evidence={1:(1.,0.),2:(1.,0.)}
    return c,meta,qd,base,y,rows,receipt,evidence

class Contracts(unittest.TestCase):
    def test_literal_null_and_empty_field_are_different(self):
        r=read_csv(io.StringIO('response_type,x\nnull,1\nhomogeneous,\n'))
        self.assertEqual(r.response_type.tolist(),['null','homogeneous']);self.assertTrue(np.isnan(r.x.iloc[1]))
    def test_paired_identity(self):
        rng=np.random.default_rng(17);y,f,d=rng.normal(size=(3,100))
        np.testing.assert_allclose(actual_gain(y-f,d),(y-f)**2-(y-f-d)**2,rtol=1e-12,atol=1e-12)
    def test_single_label_charge_across_counterfactual_states(self):
        c,*_=fixture();r=dict(household_id='h',window=0,case=0,query_cost=1.,label_arrival_clock=20.)
        receipt=row_receipt([r,r],c);self.assertEqual(receipt['total_upfront_cost'],4.)
    def test_anchor_cannot_reopen_rejected_state_or_price(self):
        c,m,q,b,y,rows,receipt,e=fixture();e[2]=(-.01,0.)
        m['base_score'][0,0:100]=.01
        model=v11.fit_gain(rows,learner_config(c));choice=veto_choice(m,e,model,c,.5,.02,192.)
        self.assertFalse(np.any(choice[m['state']==2]>=0));self.assertFalse(np.any(choice[:100]>=0))
        ticks,picks,last=monitor_schedule(m,q,e,c,.02,False)
        self.assertTrue(all(m['state'][p]==1 for part in picks for p in part))
    def test_horizon_excludes_strict_equality_and_pending_labels(self):
        c,m,q,b,y,rows,receipt,e=fixture()
        normal=monitor_schedule(m,q,e,c,.02,False);useful=monitor_schedule(m,q,e,c,.02,True)
        self.assertEqual(sum(map(len,normal[1])),192);self.assertEqual(sum(map(len,useful[1])),120)
        self.assertEqual(len(useful[1][15]),0)
        out=anchored_monitor(m,q,b,y,rows,receipt,e,c,.5,.02,True)
        self.assertEqual(out[1]['monitor_pending'],0);self.assertEqual(out[1]['monitor_useless_horizon'],0)
    def test_unpurchased_payload_invariance(self):
        c,m,q,b,y,rows,receipt,e=fixture()
        original=anchored_monitor(m,q,b,y,rows,receipt,e,c,.5,.02,True)
        requested={r['position'] for r in original[2]};labels={(r['household_index'],r['window'],r['case']) for r in original[2]}
        poison=copy.deepcopy(q);py=y.copy();r=poison['readings'][0].ravel()
        for p in range(len(r)):
            if p not in requested:r[p]=np.nan
        poison['readings'][1][:]=np.nan
        for idx in np.ndindex(py.shape):
            if idx not in labels:py[idx]=np.nan
        other=anchored_monitor(m,poison,b,py,rows,receipt,e,c,.5,.02,True)
        np.testing.assert_array_equal(original[0],other[0]);self.assertEqual(original[1],other[1])
        self.assertEqual([r['model_sha256'] for r in original[3]],[r['model_sha256'] for r in other[3]])
    def test_future_payload_before_maturity_invariance(self):
        c,m,q,b,y,rows,receipt,e=fixture();original=anchored_monitor(m,q,b,y,rows,receipt,e,c,.5,.02,True)
        future=copy.deepcopy(q);future['readings'][0][:,:,:,12:]+=10000.;fy=y.copy();fy[:,:,12:]+=10000.
        changed=anchored_monitor(m,future,b,fy,rows,receipt,e,c,.5,.02,True)
        np.testing.assert_array_equal(original[0][q['cutoff']<=20],changed[0][q['cutoff']<=20])
    def test_rejected_states_do_not_purchase_monitoring(self):
        c,m,q,b,y,rows,receipt,e=fixture();e={1:(-.1,0.),2:(-.1,0.)}
        out=anchored_monitor(m,q,b,y,rows,receipt,e,c,.5,.02,True)
        self.assertTrue((out[0]==-1).all());self.assertEqual(out[1]['monitor_requested'],0)
    def test_reference_learner_is_not_mutated_by_v12_selection(self):
        c,*_=fixture();old=copy.deepcopy(c['v11']);c['v12']['selected_ridge']=.1;c['v12']['selected_gain_prior']='zero'
        transformed=learner_config(c);self.assertEqual(c['v11'],old);self.assertEqual(transformed['v11']['selected_ridge'],.1)
    def test_complete_grid_detects_null_omission(self):
        import itertools,pandas as pd
        c,*_=fixture();cols=['seed','condition','response_type','budget_per_case','price','policy']
        df=pd.DataFrame(itertools.product([123],c['v10']['scenarios'],c['study']['response_types'],[.2,.5],[0.,.02],c['v12']['policies']),columns=cols)
        self.assertTrue(completeness(df,c,[123])['passed'])
        self.assertFalse(completeness(df[df.response_type!='null'],c,[123])['passed'])
if __name__=='__main__':unittest.main(verbosity=2)
