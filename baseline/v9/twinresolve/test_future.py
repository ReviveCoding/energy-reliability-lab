"""Mechanism tests that address new causal and numerical risks."""
import json
import unittest
import numpy as np
from scipy.optimize import minimize
from bridge import ROOT
from future import (Params,DelayedFilter,controlled_data,forecast_distributions,
                    expected_score,score_gradient,optimize_score,decide_from_bank)
from delayed_baselines import dormplus
from external import features
import pandas as pd


class FutureTests(unittest.TestCase):
    def setUp(self):
        self.cfg=json.loads((ROOT/'v9/twinresolve/protocol.json').read_text())
        self.cfg.update(controlled_calibration_n=80,controlled_test_n=100)

    def test_batch_gaussian_matches_delayed_filter(self):
        """Unconditional finite Gaussian conditioning independently checks filter."""
        p=Params(0.,.8,.75*(1-.8**2),.25)
        cal=np.array([.2,-.3,.1,.8,-.5,.2,.1,.4]*4)
        f=DelayedFilter(cal,p,24)
        time=np.arange(-len(cal),6)
        cov=.75*np.power(.8,np.abs(time[:,None]-time[None,:]))+.25*np.eye(len(time))
        # At t=5: releases of Y0 (noise .65^2) and Y3 (noise .65^2).
        values={0:.4,3:-.7}
        for t in range(6):
            if t-2 in values:f.observe(t-2,values[t-2],.65**2,2)
            if t<5:f.advance()
        inds=list(range(len(cal)))+[len(cal),len(cal)+3]
        obs=np.r_[cal,.4,-.7]
        oc=cov[np.ix_(inds,inds)]+np.diag([0.]*len(cal)+[.65**2,.65**2])
        cross=cov[-1,inds]
        expected_mean=float(cross@np.linalg.solve(oc,obs))
        expected_var=float(cov[-1,-1]-cross@np.linalg.solve(oc,cross))
        mean,sd=f.forecast()
        self.assertAlmostEqual(mean,expected_mean,places=10)
        self.assertAlmostEqual(sd**2,expected_var,places=10)

    def test_no_future_targets_or_releases(self):
        cal,y,p=controlled_data(991,.8,self.cfg);rng=np.random.default_rng(11)
        cr=cal[:,None]+rng.normal(size=(len(cal),2))*[.65,.2]+[.15,.03]
        r=y[:,None]+rng.normal(size=(len(y),2))*[.65,.2]+[.15,.03]
        before,_,_=forecast_distributions(cal,cr,y,r,self.cfg,p)
        yy=y.copy();rr=r.copy();cut=47
        yy[cut-23:]+=1000;rr[cut-1:,0]-=900;rr[cut-7:,1]+=800
        after,_,_=forecast_distributions(cal,cr,yy,rr,self.cfg,p)
        for name in before:np.testing.assert_array_equal(before[name][:cut+1],after[name][:cut+1])

    def test_no_information_negative_control(self):
        cal,y,p=controlled_data(992,0.,self.cfg)
        cr=np.column_stack([cal+.15,cal+.03]);r=np.column_stack([y+.15,y+.03])
        d,_,_=forecast_distributions(cal,cr,y,r,self.cfg,p)
        np.testing.assert_allclose(d['oracle_prior'],d['oracle_conditional'],atol=1e-14)

    def test_arrival_validation(self):
        f=DelayedFilter(np.zeros(30),Params(0.,.8,.27,.25))
        with self.assertRaises(ValueError):f.observe(0,1.,.1,2)

    def test_gradient_and_hull_optimum(self):
        rng=np.random.default_rng(93)
        for i in range(12):
            mu=float(rng.normal());sd=float(rng.uniform(.3,1.5));alpha=.2
            b=np.array([-1.,1.5]);eps=1e-6
            numerical=np.array([(expected_score(mu,sd,b+eps*np.eye(2)[j],alpha)-expected_score(mu,sd,b-eps*np.eye(2)[j],alpha))/(2*eps) for j in range(2)])
            np.testing.assert_allclose(score_gradient(mu,sd,b,alpha),numerical,rtol=1e-5,atol=1e-7)
            points=np.column_stack([-rng.uniform(.05,3,6),rng.uniform(.05,3,6)])
            optimum,kkt=optimize_score(points,mu,sd,alpha)
            self.assertLess(kkt,1e-8)
            ref=minimize(lambda w:expected_score(mu,sd,w@points,alpha),np.ones(6)/6,
                jac=lambda w:points@score_gradient(mu,sd,w@points,alpha),method='SLSQP',bounds=[(0,1)]*6,
                constraints=[{'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(6)}],
                options={'ftol':1e-11,'maxiter':100})
            self.assertLessEqual(expected_score(mu,sd,optimum,alpha),ref.fun+1e-7)

    def test_direction_not_symmetric(self):
        b=np.array([-1.3,.5]);g=score_gradient(0.,1.,b,.2)
        self.assertLess(g[1],0.)
        self.assertLess(expected_score(0.,1.,b+[0.,.01],.2),expected_score(0.,1.,b,.2))
        self.assertGreater(expected_score(0.,1.,b-[0.,.01],.2),expected_score(0.,1.,b,.2))

    def test_local_expected_descent_and_shared_hull(self):
        rng=np.random.default_rng(17)
        bank=np.stack([np.column_stack([-rng.uniform(.1,2,6),rng.uniform(.1,2,6)]) for _ in range(8)])
        ref=bank.mean(1);dist={'plugin_adaptive_bias':np.column_stack([rng.normal(size=8),np.ones(8)])}
        out,diag=decide_from_bank(bank,ref,dist,self.cfg)
        self.assertLessEqual(max(d['predicted_score_change'] for d in diag),1e-10)
        self.assertLessEqual(max(d['signed_derivative'] for d in diag),1e-8)
        np.testing.assert_allclose(out['plugin_local_score'],ref+self.cfg['local_step']*(out['plugin_adaptive_bias_score']-ref))

    def test_supervision_maturity_47(self):
        stage2_lag,final_lag=self.cfg['release_lags'][1:]
        i=20;last_affected=i+final_lag-1
        self.assertEqual(last_affected+final_lag,i+47)
        self.assertGreater(last_affected+final_lag,i+final_lag)

    def test_dormplus_delayed_information_and_scale(self):
        rng=np.random.default_rng(718)
        bank=np.stack([np.column_stack([-rng.uniform(.1,2,6),rng.uniform(.1,2,6)]) for _ in range(80)])
        y=rng.normal(size=80);alter=y.copy();alter[24:]+=900
        for optimistic in [False,True]:
            b,w=dormplus(bank,y,.2,24,optimistic)
            changed,_=dormplus(bank,alter,.2,24,optimistic)
            np.testing.assert_array_equal(b[:48],changed[:48])
            _,scaled=dormplus(3*bank,3*y,.2,24,optimistic)
            np.testing.assert_allclose(w,scaled,atol=1e-12)
            self.assertTrue(np.all(w>=0));np.testing.assert_allclose(w.sum(1),1.)

    def test_external_calibration_gap_propagates_uncertainty(self):
        cal,y,p=controlled_data(992,.95,self.cfg)
        cr=np.column_stack([cal+.15,cal+.03]);r=np.column_stack([y+.15,y+.03])
        pred,log,_=forecast_distributions(cal,cr,y,r,self.cfg,p,calibration_gap=24)
        f=DelayedFilter(cal,p)
        for _ in range(24):f.advance()
        np.testing.assert_allclose(pred['oracle_prior'][0],f.forecast(),atol=1e-12)
        self.assertEqual(log['calibration_gap'],24)

    def test_external_power_features_use_matured_targets_only(self):
        rng=np.random.default_rng(193)
        y=rng.normal(size=800);weather=rng.normal(size=(800,5))
        times=pd.Series(pd.date_range('2020-01-01',periods=800,freq='10min'))
        x,_,orig,cutoffs=features(y,weather,times,24)
        index=20;origin=orig[index];cut=cutoffs[index]
        self.assertEqual(cut,origin-6*24+6)
        changed=y.copy();changed[cut:]+=900
        other,_,_,_=features(changed,weather,times,24)
        np.testing.assert_array_equal(x[:index+1],other[:index+1])
        matured=y.copy();matured[cut-1]+=2
        allowed,_,_,_=features(matured,weather,times,24)
        self.assertNotEqual(x[index,0],allowed[index,0])


if __name__=='__main__':unittest.main(verbosity=2)
