import json,unittest
from pathlib import Path
import numpy as np
import pandas as pd
from bridge import baseline,future9,v4,delayed9
from core import (Filter,fit_ar1,distributions,historical_errors,reduced_legacy,
    dormplus_missing,decisions,apply_calibration,hull_optimum,safe_expected_score)
from data import household_features

class CoreTests(unittest.TestCase):
    def setUp(self):
        self.cfg=json.loads((Path(__file__).parent/'protocol.json').read_text())
        self.cfg.update(controlled_calibration_n=200,controlled_test_n=100,calibration_minimum=16)
        self.cal,self.y,self.p=future9.controlled_data(99965002,.8,self.cfg)
        self.cr,self.r=v4.make_releases(self.cal,self.y,99965003,self.cfg,'independent')

    def test_reduced_baseline_is_exact_frozen_subset(self):
        bank,b,diag=reduced_legacy(self.cal,self.cr,self.y,self.r,self.cfg)
        old=baseline.run_stream(self.cal,self.cr,self.y,self.r,self.cfg,keep=False)[-1]
        for name in self.cfg['experts']+['gradient_gaussian']:
            np.testing.assert_array_equal(b[name],old[name])
        self.assertLess(diag['ledger_error'],1e-9)

    def test_dormplus_matches_frozen_complete_data_baseline(self):
        rng=np.random.default_rng(99965006)
        bank=np.stack([np.column_stack([-rng.uniform(.1,3,6),rng.uniform(.1,3,6)]) for _ in self.y])
        new_b,new_w=dormplus_missing(bank,self.y,.2,24)
        old_b,old_w=delayed9.dormplus(bank,self.y,.2,24,False)
        np.testing.assert_array_equal(new_b,old_b);np.testing.assert_array_equal(new_w,old_w)

    def test_ar1_ols_and_zero_observation_noise(self):
        p,log=fit_ar1(self.cal);self.assertEqual(p.outcome_noise,0.)
        x=self.cal[:-1]-self.cal.mean();y=self.cal[1:]-self.cal.mean()
        self.assertAlmostEqual(p.rho,float(np.clip(x@y/(x@x),0,.995)),places=14)
        self.assertEqual(log['adjacent_pairs'],len(self.cal)-1)

    def test_filter_matches_v9_on_complete_history(self):
        a=Filter(self.cal,self.p);b=future9.DelayedFilter(self.cal,self.p)
        for t in range(60):
            for stage,lag in enumerate([2,8,24]):
                i=t-lag
                if i<0:continue
                value=self.y[i] if stage==2 else self.r[i,stage]-[.15,.03][stage]
                variance=0. if stage==2 else [.65**2,.2**2][stage]
                a.observe(i,value,variance,lag);b.observe(i,value,variance,lag)
            np.testing.assert_allclose(a.forecast(),b.forecast(),atol=1e-12)
            a.advance();b.advance()

    def test_ar1_filter_equals_batch_gaussian_conditioning(self):
        p=future9.Params(0.,.8,.36,0.)
        cal=np.array([.2,-.3,.1,.8,-.5,.2,.1,.4]*4);f=Filter(cal,p)
        time=np.arange(-len(cal),6);cov=np.power(.8,np.abs(time[:,None]-time[None,:]))
        for t in range(6):
            if t-2 in {0,3}:f.observe(t-2,{0:.4,3:-.7}[t-2],.65**2,2)
            if t<5:f.advance()
        ids=list(range(len(cal)))+[len(cal),len(cal)+3];obs=np.r_[cal,.4,-.7]
        oc=cov[np.ix_(ids,ids)]+np.diag([0.]*len(cal)+[.65**2,.65**2]);cross=cov[-1,ids]
        m=cross@np.linalg.solve(oc,obs);v=cov[-1,-1]-cross@np.linalg.solve(oc,cross)
        np.testing.assert_allclose(f.forecast(),[m,np.sqrt(v)],atol=1e-10)

    def test_no_immature_target_or_release_changes_distribution(self):
        params={'latent':self.p,'ar1':fit_ar1(self.cal)[0]}
        a,_,_=distributions(self.cal,self.cr,self.y,self.r,self.cfg,params)
        yy=self.y.copy();rr=self.r.copy();cut=47
        yy[cut-23:]+=1000;rr[cut-1:,0]-=900;rr[cut-7:,1]+=800
        b,_,_=distributions(self.cal,self.cr,yy,rr,self.cfg,params)
        for name in a:np.testing.assert_array_equal(a[name][:cut+1],b[name][:cut+1])

    def test_delayed_calibration_cannot_read_future_final(self):
        pred,_,_=distributions(self.cal,self.cr,self.y,self.r,self.cfg,{'ar1':fit_ar1(self.cal)[0]})
        rng=np.random.default_rng(99965004)
        bank=np.stack([np.column_stack([-rng.uniform(.1,3,6),rng.uniform(.1,3,6)]) for _ in self.y])
        ref=bank.mean(1);hist={'ar1':rng.normal(size=100)}
        a,_=decisions(bank,ref,pred,hist,self.y,self.cfg)
        yy=self.y.copy();yy[25:]+=1000
        b,_=decisions(bank,ref,pred,hist,yy,self.cfg)
        for name in a:np.testing.assert_array_equal(a[name][:49],b[name][:49])
        self.assertGreater(float(abs(a['ar1_empirical'][49:]-b['ar1_empirical'][49:]).sum()),0.)

    def test_support_and_order_survive_calibration_and_blend(self):
        points=np.array([[[-1.,2.],[-2.,1.]]]*20);ref=points.mean(1)
        pred={name:np.column_stack([np.zeros(20),np.ones(20)]) for name in ['latent','ar1']}
        hist={name:np.linspace(-3,3,100) for name in pred}
        b,_=decisions(points,ref,pred,hist,np.zeros(20),self.cfg)
        for strength in [0.,.5,1.]:
            for step in [.25,.5,1.]:
                for value in apply_calibration(b,ref,strength,step).values():
                    self.assertTrue(np.all(value[:,0]<=value[:,1]))
        np.testing.assert_array_equal(apply_calibration(b,ref,0,1)['ar1_calibrated'],b['ar1_direct'])

    def test_missing_final_keeps_time_and_finite_predictions(self):
        yy=self.y.copy();yy[[3,18,46]]=np.nan;rr=self.r.copy();rr[[3,18,46]]=np.nan
        cc=self.cal.copy();cc[80]=np.nan;cr=self.cr.copy();cr[80]=np.nan
        pred,_,timing=distributions(cc,cr,yy,rr,self.cfg,{'ar1':fit_ar1(cc)[0]})
        self.assertTrue(np.isfinite(pred['ar1']).all());self.assertEqual(len(pred['ar1']),len(yy))
        self.assertTrue(all(t-i==lag for t,i,stage,lag in timing))
        self.assertFalse(any(i in [3,18,46] for t,i,stage,lag in timing))

    def test_hourly_features_obey_maturity(self):
        target=pd.Series(np.arange(400,dtype=float),index=pd.date_range('2000-01-01',periods=400,freq='1h'))
        x=household_features(target);changed=target.copy();cut=250;changed.iloc[cut-23:]+=1000
        np.testing.assert_array_equal(x[:cut+1],household_features(changed)[:cut+1])
        self.assertEqual(x[cut,0],target.iloc[cut-24])

    def test_expected_score_guard_handles_only_roundoff(self):
        points=np.array([[[-1.,1.],[-1.,2.]]]*4)
        ref=points.mean(1);ref[:,0]=np.nextafter(-1.,-np.inf)
        pred={'ar1':np.array([[0.,1.]]*4)};history={'ar1':np.linspace(-2,2,100)}
        out,_=decisions(points,ref,pred,history,np.zeros(4),self.cfg,centers=np.ones(4))
        self.assertTrue(np.isfinite(out['ar1_hull']).all())
        ref[:,0]=-1.01
        with self.assertRaises(ValueError):decisions(points,ref,pred,history,np.zeros(4),self.cfg,centers=np.ones(4))

    def test_support_aware_hull_matches_independent_slsqp(self):
        from scipy.optimize import minimize
        rng=np.random.default_rng(99965005)
        for _ in range(12):
            support=float(rng.uniform(-3,-.2));points=np.column_stack([rng.uniform(support,0,6),rng.uniform(.1,3,6)])
            points[0,0]=support;mu=float(rng.normal());sd=float(rng.uniform(.4,1.5))
            opt,kkt=hull_optimum(points,mu,sd,.2,support)
            other=minimize(lambda w:safe_expected_score(mu,sd,w@points,.2,support),np.ones(6)/6,
                method='SLSQP',bounds=[(0,1)]*6,constraints=[{'type':'eq','fun':lambda w:w.sum()-1}],
                options={'ftol':1e-10,'maxiter':100})
            self.assertLessEqual(safe_expected_score(mu,sd,opt,.2,support),other.fun+1e-7)
            self.assertLess(kkt,1e-7)

if __name__=='__main__':unittest.main(verbosity=2)
