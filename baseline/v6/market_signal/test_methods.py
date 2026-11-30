from __future__ import annotations
import os,sys
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
sys.dont_write_bytecode=True
import json,math,unittest
from pathlib import Path
import numpy as np
from market import mae_gamma_exact,evaluation_oracle,choose_direction,fit_gamma,clipped
from offline import mix_trees,diagnose,v5 as offline5,old4,offline3,choose_oof_weight
from sentinel import empirical_bernstein_upper,candidate_pool,audit_select,worlds,draw_observations,decide,scheduled_current,forecast_hash,normalize,v5,identify_changes
from primary_analysis import holm
ROOT=Path(__file__).resolve().parent;CFG=json.loads((ROOT/'config.json').read_text())


class Invariants(unittest.TestCase):
    def test_mse_oracle_known(self):
        B=np.ones((4,12));d=np.full_like(B,2.);state=np.zeros_like(B,int);y=np.full(12,1.6)
        loss,gamma=evaluation_oracle(B,d,state,y,np.arange(12),[.85,.05,.05,.05],'mse')
        self.assertAlmostEqual(gamma[0],.3,places=12);self.assertLess(loss,1e-25)

    def test_native_oracle_all_breakpoints(self):
        rng=np.random.default_rng(9911103)
        for trial in range(12):
            b=rng.uniform(0,4,24);d=rng.normal(0,4,24);y=rng.uniform(0,4,24);w=rng.uniform(.1,1,24)
            roots=np.r_[0.,1.,(y-b)/d,-b/d];roots=roots[(roots>=0)&(roots<=1)]
            exact=min(float(w@abs(np.maximum(0,b+t*d)-y)) for t in roots)
            chosen=mae_gamma_exact(b,d,y,w)
            self.assertAlmostEqual(float(w@abs(np.maximum(0,b+chosen*d)-y)),exact,places=10)

    def test_oracle_decomposition(self):
        rng=np.random.default_rng(17);B=rng.uniform(1,3,(4,80));d=rng.normal(size=B.shape);state=rng.integers(0,3,size=B.shape);y=rng.uniform(0,4,80);ix=np.arange(80)
        best,_=evaluation_oracle(B,d,state,y,ix,[.85,.05,.05,.05],'Wh_mae');pred=clipped(B+np.array([.2,.8,.4])[state]*d,'Wh_mae')
        risk=float(np.array([.85,.05,.05,.05])@abs(pred-y).mean(1));self.assertLessEqual(best,risk+1e-12)

    def test_market_test_labels_noninterference(self):
        rng=np.random.default_rng(22);n=900;B=rng.normal(size=(4,n));dirs=[rng.normal(size=B.shape) for _ in range(3)];state=rng.integers(0,3,size=B.shape);y=rng.normal(size=n)
        base=np.arange(100);select=np.arange(110,510);gate=np.arange(520,700);cfg=CFG['market']
        j,log=choose_direction(B,dirs,state,y,select,base,cfg,'mse','shrink_profile_oof');gamma=fit_gamma(B,dirs[j],state,y,gate,cfg,'mse')
        altered=y.copy();altered[700:]=100000
        jj,ll=choose_direction(B,dirs,state,altered,select,base,cfg,'mse','shrink_profile_oof');gg=fit_gamma(B,dirs[jj],state,altered,gate,cfg,'mse')
        self.assertEqual(j,jj);self.assertEqual(log,ll);np.testing.assert_array_equal(gamma,gg)

    def test_empirical_bound_formula_and_scaling(self):
        x=np.array([-.5,.2,.1,.8]);delta=.01;b=2.
        expected=x.mean()+np.sqrt(2*x.var(ddof=1)*np.log(2/delta)/len(x))+7*b*np.log(2/delta)/(3*(len(x)-1))
        self.assertAlmostEqual(empirical_bernstein_upper(x,b,delta),expected)
        self.assertAlmostEqual(empirical_bernstein_upper(3*x+2,3*b,delta),3*expected+2)

    def test_insufficient_audit_abstains(self):
        Q=np.full((3,2),1/6);f={'x':dict(joint=Q,difference=np.zeros((3,2)),full_range=0.)}
        _,info=audit_select(Q,f,np.array([[0,0]]),.05,1,1e-6,'eb');self.assertFalse(info['adopted'])

    def test_empirical_win_is_not_certificate(self):
        Q=np.full((3,2),1/6);R=np.array([[.3,.03],[.3,.03],[.3,.04]]);d=np.log(normalize(Q)/normalize(R));f={'x':dict(joint=R,difference=d,full_range=float(np.ptp(d)))};audit=np.array([[0,0],[1,0]])
        _,erm=audit_select(Q,f,audit,.05,1,1e-6,'erm');_,eb=audit_select(Q,f,audit,.05,1,1e-6,'eb')
        self.assertTrue(erm['adopted']);self.assertFalse(eb['adopted'])

    def test_range_does_not_use_audit_extrema(self):
        cfg=CFG['sentinel'];A,p0,ws=worlds(cfg,'strong_control');Q0=A*p0[None];fit=draw_observations(ws['prior_shift'],20,8)
        frozen=candidate_pool(Q0,ws['prior_shift'],A,fit,cfg)
        for item in frozen.values():self.assertEqual(item['full_range'],float(np.ptp(item['difference'])))
        before={k:v['full_range'] for k,v in frozen.items()};audit=np.array([[0,0],[0,0]])
        audit_select(Q0,frozen,audit,.05,1,1e-6,'eb');self.assertEqual(before,{k:v['full_range'] for k,v in frozen.items()})

    def test_audit_not_candidate_input(self):
        cfg=CFG['sentinel'];A,p0,ws=worlds(cfg,'strong_control');counts=np.round(A*2048).astype(int);events=np.ones(9,int)*30
        current=draw_observations(ws['prior_shift'],100,92);changed=current.copy();changed[1::2,1]=(changed[1::2,1]+1)%4
        a,_,fa=decide(counts,p0,events,current,cfg,1);b,_,fb=decide(counts,p0,events,changed,cfg,1)
        for k in fa:np.testing.assert_array_equal(fa[k]['joint'],fb[k]['joint'])
        np.testing.assert_array_equal(a['supervised_fit'],b['supervised_fit'])

    def test_arrival_prefix_and_future_noninterference(self):
        x=np.arange(400).reshape(200,2);before,n,requested=scheduled_current(x,8,4,2)
        self.assertEqual(n,10);self.assertEqual(requested,18);changed=x.copy();changed[n:]=-999
        after,_,_=scheduled_current(changed,8,4,2);np.testing.assert_array_equal(before,after)
        self.assertEqual(scheduled_current(x,8,24,2)[1],0)

    def test_same_event_world_without_current_labels(self):
        cfg=CFG['sentinel'];A,p0,ws=worlds(cfg,'strong_control');counts=np.round(A*2048).astype(int)
        one=draw_observations(ws['prior_shift'],1000,27);two=draw_observations(ws['same_events_law_shift'],1000,27);np.testing.assert_array_equal(one[:,0],two[:,0])
        empty=np.empty((0,2),int);event1=np.bincount(one[:,0],minlength=9);event2=np.bincount(two[:,0],minlength=9)
        a,_,_=decide(counts,p0,event1,empty,cfg,1);b,_,_=decide(counts,p0,event2,empty,cfg,1)
        self.assertEqual({k:forecast_hash(v) for k,v in a.items()},{k:forecast_hash(v) for k,v in b.items()})

    def test_agnostic_witness_with_zero_event(self):
        r=np.array([.85,.15,0.]);Q0=np.array([[.05,.15],[.4,.1],[.1,.2]]);Q1=np.array([[.3,.1],[.05,.35],[.1,.1]])
        region=v5.JointSet(np.zeros((3,2)),np.ones((3,2)),r,r);witness=r[:,None]*normalize(Q0)
        self.assertFalse(region.contains(Q0));self.assertTrue(region.contains(witness))
        a,_=v5.robust_gate(Q0,Q1,region,[0,.25,.5,.75,1.],1e-6);self.assertEqual(a,0)

    def test_all_outputs_joint_coherence(self):
        cfg=CFG['sentinel'];A,p0,ws=worlds(cfg,'strong_control');counts=np.round(A*2048).astype(int);current=draw_observations(ws['same_events_law_shift'],1024,57)
        out,_,_=decide(counts,p0,np.ones(9,int)*100,current,cfg,1)
        for Q in out.values():
            self.assertGreater(Q.min(),0);self.assertAlmostEqual(Q.sum(),1,places=12)
            self.assertLess(v5.coherence(v5.tree_from_full(Q.reshape(3,3,4))),3e-12)

    def test_law_detector_uses_current_labels(self):
        cfg=CFG['sentinel'];A,p0,ws=worlds(cfg,'strong_control');counts=np.round(A*2048).astype(int)
        d=identify_changes(counts,p0,draw_observations(ws['same_events_law_shift'],2048,116),.05,1)
        self.assertTrue(d['law_rejected']);self.assertFalse(d['prior_rejected'])

    def test_crossfit_contract_and_disjointness(self):
        cfg={**CFG['offline'],'fit_episodes':160,'contract_episodes':40,'tune_episodes':40,'select_episodes':80,'test_episodes':80}
        data=offline3.generate_data(9911103,cfg,'dependent');ix=old4.reserve_indices(cfg);G,D,contracts,_=old4.fit_sources(data,cfg,ix,'common');contract=contracts['independent_reserve']
        trees=[old4.build_tree(G,D,contract,w,cfg)[0] for w in (np.array([1.,0,0]),np.array([0.,1,0]),np.array([0.,0,1]))]
        selection=ix['select'];val=[selection[::2],selection[1::2]]
        for x in val:self.assertEqual(len(np.intersect1d(x,np.setdiff1d(selection,x))),0)
        weight,_=choose_oof_weight([trees,trees],data,val);out=mix_trees(trees,weight)
        self.assertLess(diagnose(out)['root_leaf_error'],3e-9)
        for key in ('p0','rho1','rho2'):np.testing.assert_allclose(out[key],contract[key],atol=3e-9,rtol=0)

    def test_holm_monotone_adjustment(self):
        np.testing.assert_allclose(holm([.01,.04,.03]),[.03,.06,.06])

if __name__=='__main__':unittest.main(verbosity=2)
