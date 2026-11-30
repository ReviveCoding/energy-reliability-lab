"""Independent mechanism, information-boundary and constraint checks."""
import unittest
import numpy as np
from scipy.stats import norm
import core
import reference_v1 as ref


class Invariants(unittest.TestCase):
    def setUp(self):
        self.random=np.random.default_rng(928374)
        self.ns=ref.anchor_system()[-1]

    def test_weak_teacher_matches_immutable_reference(self):
        bank=ref.make_bank(self.random,32)
        for b,degraded in core.factorial_banks(bank).values():
            for u in (b.u0,b.u1):
                np.testing.assert_allclose(core.teacher(b.s0,b.temperature,u,1.,degraded),
                                           ref.simulator(b.s0,b.temperature,u,degraded),atol=2e-14,rtol=0)

    def test_diagnostic_null_safety_and_legacy_exception(self):
        name,bank,audit=core.select_diagnostic(self.ns,.04)
        self.assertEqual(name,"safe_large_reversal")
        self.assertTrue(all(row["feasible"] for row in audit))
        self.assertLess(np.linalg.norm(core.response_basis(bank,self.ns)[0]),1e-10)
        for temperature in (8.,20.,32.,43.):
            b=ref.PairBank(bank.s0,np.array([temperature]),bank.u0,bank.u1)
            for degraded in (False,True):
                self.assertLess(abs(core.residual_response(b,0,degraded)[0]),1e-12)
        sa,_,ua,_,_=ref.anchor_system()
        self.assertGreater(ref.baseline(sa,ua).max(),9)

    def test_all_teacher_variants_respect_feasible_control_envelope(self):
        bank=ref.make_bank(self.random,40)
        for b,degraded in core.factorial_banks(bank).values():
            for strength in (0.,1.,3.):
                for u in (b.u0,b.u1):
                    lo,hi=core.conservative_path_bounds(b.s0,u)
                    y=core.teacher(b.s0,b.temperature,u,strength,degraded)
                    self.assertGreaterEqual(float(y.min()),1-1e-10)
                    self.assertLessEqual(float(y.max()),9+1e-10)
                    self.assertTrue(np.all(y>=lo-1e-10) and np.all(y<=hi+1e-10))

    def test_residualization_is_orthogonal_and_preserves_anchor(self):
        bank=ref.make_bank(self.random,100)
        x,a=core.response_basis(bank,self.ns)
        gamma,info=core.residualize(x,a)
        self.assertLess(info["old_new_inner_product_max"],1e-10)
        sa,ta,ua,_,_=ref.anchor_system()
        old=core.old_basis(sa,ta,ua,self.ns)
        new=core.area(ua)-old@gamma
        self.assertLess(float(np.max(np.abs(old))),1e-12)
        self.assertLess(float(np.max(np.abs(new))),1e-12)

    def test_transformed_penalty_matches_raw_ridge_out_of_sample(self):
        x=self.random.normal(size=(50,5));a=self.random.normal(size=50)
        xd=self.random.normal(size=(80,5));ad=self.random.normal(size=80)
        y=self.random.normal(size=50);sigma=.4
        gamma,_=core.residualize(xd,ad)
        raw=np.column_stack([x,a])
        expected=np.linalg.solve(raw.T@raw+sigma**2*np.eye(6),raw.T@y)
        model=core.fit_area(x,a,y,sigma,gamma,1.)
        np.testing.assert_allclose(np.r_[model.old_weights,model.area_weight],expected,rtol=1e-10,atol=1e-11)
        np.testing.assert_allclose(core.predict_response(model,xd,ad),
                                   np.column_stack([xd,ad])@expected,rtol=1e-10,atol=1e-11)

    def test_independent_admission_margin_and_family_critical_value(self):
        old=np.zeros(30);observed=np.ones(30)
        chosen,rows=core.admission({1.:np.ones(30),4.:np.full(30,3.),16.:np.zeros(30)},old,observed,.025,1e-5)
        self.assertEqual(chosen,1.)
        self.assertFalse(rows[1]["accepted"])
        _,single=core.admission({1.:np.ones(30)},old,observed,.025,1e-5)
        self.assertGreater(rows[0]["critical_value"],single[0]["critical_value"])
        tiny,_=core.admission({1.:np.full(30,.001)},old,np.full(30,.001),.025,1e-5)
        self.assertIsNone(tiny)

    def test_known_pair_sigma_diagnostic_no_extra_sqrt_two(self):
        obs=np.full(16,.01)
        result=core.diagnose(obs,.04,.025)
        self.assertAlmostEqual(result["diagnostic_z"],1.)
        self.assertAlmostEqual(result["diagnostic_p"],2*norm.sf(1.))
        self.assertFalse(result["diagnostic_detected"])

    def test_graybox_preserves_anchors_and_entire_temperature_envelope(self):
        bank=ref.make_bank(self.random,80)
        x=core.gray_response_basis(bank)
        model=core.fit_gray(x,x@np.array([.02,.004,.002]),.04,self.ns.shape[1])
        tc=np.linspace(-1.2,2.3,301)
        b=model.gray_weights
        eta_c=.93+b[1]*tc
        eta_d=1/(1/.94-b[0]-b[2]*tc)
        self.assertTrue(np.all((eta_c>=.8-1e-9)&(eta_c<=.98+1e-9)))
        self.assertTrue(np.all((eta_d>=.8-1e-9)&(eta_d<=.98+1e-9)))
        sa,ta,ua,_,_=ref.anchor_system()
        np.testing.assert_array_equal(core.gray_basis(sa,ta,ua)@b,np.zeros((3,ref.H)))
        for bnk,degraded in core.factorial_banks(bank).values():
            metrics=core.evaluate(bnk,1.,degraded,model,self.ns)
            self.assertEqual(metrics["increment_violation_rate"],0)
            self.assertEqual(metrics["operating_violation_rate"],0)

    def test_total_cost_ledger_rejects_reused_admission_ids(self):
        from run import cost_rows
        rows=cost_rows(1,"null",3,"method",{"fit":["fit:0"],"diagnostic":["diag:0"],"admission":["admit:0"]})
        self.assertEqual(sum(row["physical_rollouts"] for row in rows),6)
        with self.assertRaises(AssertionError):
            cost_rows(1,"null",3,"method",{"fit":["fit:0"],"diagnostic":["diag:0"],"admission":["fit:0"]})


if __name__=="__main__":unittest.main()
