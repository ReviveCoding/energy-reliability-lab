"""Mechanistic, cost, information-boundary and certificate checks for v4."""
import json
from pathlib import Path
import unittest
import numpy as np
from scipy.stats import chi2,norm
import core
import legacy_v3 as legacy
import reference_v1 as ref


class Invariants(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(428739)
        self.ns=ref.anchor_system()[-1]
        self.cfg=json.loads((Path(__file__).resolve().parent/'protocol.json').read_text())
        self.box=self.cfg['gray_box']

    def test_original_teacher_and_no_order_null(self):
        bank=ref.make_bank(self.rng,25)
        for b,degraded in legacy.factorial_banks(bank).values():
            for u in (b.u0,b.u1):
                np.testing.assert_allclose(legacy.teacher(b.s0,b.temperature,u,1.,degraded),ref.simulator(b.s0,b.temperature,u,degraded),atol=2e-14,rtol=0)
        _,w,_=legacy.select_diagnostic(self.ns,.04)
        self.assertLess(abs(legacy.residual_response(w,0)[0]),1e-12)
        self.assertLess(np.linalg.norm(legacy.response_basis(w,self.ns)[0]),1e-10)

    def test_original_anchor_equality_is_not_safety(self):
        sa,ta,ua,_,_=ref.anchor_system()
        self.assertAlmostEqual(ref.baseline(sa,ua)[-1,-1],9.464)
        self.assertEqual(int((ref.baseline(sa,ua)>9).sum()),2)
        for dimension in (3,4):
            z=core.gray_basis(sa,ta,ua,dimension)
            np.testing.assert_array_equal(z,np.zeros_like(z))

    def test_area_increment_equals_declared_efficiency_equations(self):
        bank=ref.make_bank(self.rng,40);b=np.array([.01,.012,.004,.008])
        for u in (bank.u0,bank.u1):
            dc=ref.DT*np.maximum(u,0);dd=ref.DT*np.maximum(-u,0)
            cp=np.cumsum(dc,axis=1)-dc;dp=np.cumsum(dd,axis=1)-dd;tc=((bank.temperature-20)/10)[:,None]
            direct=ref.baseline(bank.s0,u)+core.gray_basis(bank.s0,bank.temperature,u)@b
            increments=(.93+b[1]*tc-b[3]*dp/10)*dc-(1/.94-b[0]-b[2]*tc-b[3]*cp/10)*dd
            np.testing.assert_allclose(direct,ref.CAPACITY*bank.s0[:,None]+np.cumsum(increments,axis=1),atol=2e-14,rtol=0)

    def test_gray4_vertex_constraints_cover_interior_and_feasible_paths(self):
        bank=ref.make_bank(self.rng,120);z=core.gray_response(bank)
        model=core.fit_gray(z,legacy.residual_response(bank,3.),.04,self.box,True,4.)
        b=model.coefficients
        tc=self.rng.uniform(-1.2,2.3,1000);cc=self.rng.uniform(0,18,1000);dd=self.rng.uniform(0,18,1000)
        eta=.93+b[1]*tc-b[3]*dd/10;inverse=1/.94-b[0]-b[2]*tc-b[3]*cc/10
        self.assertTrue(np.all((eta>=.8-1e-9)&(eta<=.98+1e-9)))
        self.assertTrue(np.all((inverse>=1/.98-1e-9)&(inverse<=1/.8+1e-9)))
        for bnk,degraded in legacy.factorial_banks(bank).values():
            core.validate_bank_box(bnk,self.box)
            metrics=core.evaluate(model,bnk,3.,degraded,self.ns)
            self.assertEqual(metrics['increment_violation_rate'],0.)
            self.assertEqual(metrics['operating_violation_rate'],0.)
            self.assertLess(metrics['anchor_max_change_kwh'],1e-12)

    def test_unconstrained4_is_exact_ridge_with_declared_penalty(self):
        z=self.rng.normal(size=(40,4));y=self.rng.normal(size=40)
        result=core.fit_gray(z,y,.04,self.box,False,4.)
        expected=np.linalg.solve(z.T@z+.04**2*np.diag([1,1,1,4]),z.T@y)
        np.testing.assert_allclose(result.coefficients,expected,atol=1e-12,rtol=1e-12)

    def test_old_residual_coordinate_equivalence_preserved(self):
        x=self.rng.normal(size=(40,5));a=self.rng.normal(size=40);y=self.rng.normal(size=40)
        gamma,_=legacy.residualize(self.rng.normal(size=(80,5)),self.rng.normal(size=80))
        model=core.fit_area(x,a,y,.04,gamma,4.)
        z=np.c_[x,a];expected=np.linalg.solve(z.T@z+.04**2*np.diag([1,1,1,1,1,4]),z.T@y)
        np.testing.assert_allclose(model.coefficients,expected,atol=1e-12,rtol=1e-11)

    def test_contrast_replication_is_discrete_optimum_and_cost_correct(self):
        p=np.array([.2,.3,.5]);d=np.array([.1,.5,.2]);sigma=.04;budget=9
        counts=core.allocate_replications(p,d,sigma,budget,'contrast')
        score=lambda m:float(np.sum(p*p*d*d*sigma*sigma/np.array(m)))
        alternatives=[score([i,j,budget-i-j]) for i in range(1,budget-1) for j in range(1,budget-i) if budget-i-j>=1]
        self.assertAlmostEqual(score(counts),min(alternatives),places=15)
        self.assertEqual(int(counts.sum()),budget)
        uniform=core.allocate_replications(p,d,sigma,budget,'uniform')
        self.assertLessEqual(score(counts),score(uniform)+1e-15)

    def test_frozen_contrast_noise_formula_and_no_extra_pair_factor(self):
        new=np.array([.2,-.1]);old=np.array([0.,.1]);truth=np.array([.15,.05]);p=np.array([.4,.6]);counts=np.array([3,5])
        result=core.frozen_contrast(new,old,truth,counts,p,.04,.025,1e-5)
        self.assertAlmostEqual(result['estimated_mse_difference'],float(p@((new-truth)**2-(old-truth)**2)))
        self.assertAlmostEqual(result['standard_error'],2*.04*np.sqrt(np.sum(p*p*(new-old)**2/counts)))
        self.assertAlmostEqual(result['critical_value'],norm.ppf(.975))

    def test_moment_formula_and_uniform_bound_for_data_dependent_candidates(self):
        z=self.rng.normal(size=(12,4));p=np.full(12,1/12);r=self.rng.normal(size=12);counts=np.full(12,4)
        y=r+self.rng.normal(0,.005,12)
        cert=core.moment_certificate(z,p,y,counts,.04,.025)
        self.assertEqual(cert['rank'],4)
        self.assertAlmostEqual(cert['critical_value'],chi2.ppf(.975,4))
        true_g=z.T@(p*r);e=cert['mean']-true_g
        self.assertLess(e@cert['inverse']@e,cert['critical_value'])
        fitted=np.linalg.solve(z.T@z+.001*np.eye(4),z.T@y)
        for candidate in [fitted,10*fitted]+[self.rng.normal(size=4) for _ in range(100)]:
            old=self.rng.normal(size=4)
            actual=float(p@((z@candidate-r)**2-(z@old-r)**2))
            result=core.moment_upper(candidate,old,cert,0.)
            self.assertGreaterEqual(result['upper_mse_difference']+1e-10,actual)
        candidate=self.rng.normal(size=4);old=np.zeros(4);d=candidate-old
        vg=cert['variance'];adversarial_g=cert['mean']-np.sqrt(cert['critical_value'])*vg@d/np.sqrt(d@vg@d)
        worst=float(candidate@cert['second']@candidate-2*d@adversarial_g)
        self.assertAlmostEqual(core.moment_upper(candidate,old,cert,0.)['upper_mse_difference'],worst,places=12)

    def test_unobserved_menu_rejected_and_rank_deficiency_handled(self):
        z=np.c_[np.ones(4),np.ones(4),np.arange(4),np.zeros(4)];p=np.full(4,.25)
        cert=core.moment_certificate(z,p,np.arange(4),np.ones(4,dtype=int),.04,.025)
        self.assertEqual(cert['rank'],2)
        with self.assertRaises(ValueError):core.moment_certificate(z,p,np.arange(4),np.array([1,1,0,1]),.04,.025)

    def test_regime_extension_requires_explicit_scope_and_observable(self):
        sa,ta,u,_,_=ref.anchor_system()
        with self.assertRaises(ValueError):core.scoped_charge_feature(u,np.ones(3),scope='global',provenance='observed_before_prediction')
        with self.assertRaises(ValueError):core.scoped_charge_feature(u,np.ones(3),scope='nominal_regime_only',provenance='oracle_teacher_flag')
        zero=core.scoped_charge_feature(u,np.zeros(3),scope='nominal_regime_only',provenance='observed_before_prediction')
        changed=core.scoped_charge_feature(u,np.ones(3),scope='nominal_regime_only',provenance='observed_before_prediction')
        np.testing.assert_array_equal(zero,np.zeros_like(zero))
        self.assertGreater(float(changed.max()),0)

    def test_budget_partition_and_duplicate_observation_detection(self):
        for b in self.cfg['total_budgets']:
            self.assertEqual(b//12+(b-b//12-b//3)+b//3,b)
            self.assertEqual(3*(b//3),b)
        rows=core.cost_rows('moment',1,'null',2,'uniform',{'fit_and_joint_certificate':['a','b']})
        self.assertEqual(sum(row['physical_rollouts'] for row in rows),4)
        with self.assertRaises(AssertionError):core.cost_rows('x',1,'null',2,'x',{'fit':['a'],'admission':['a']})


if __name__=='__main__':unittest.main()
