import json
import unittest
import numpy as np
from scipy.optimize import minimize
from common import ROOT, old, check_lock
from market import availability_state, correction, choose_gamma
from signal_methods import soft_joint, interval_indices, fit_arrays, calibrate_marginals, reconcile_tree, tree_from_joint


class MarketTests(unittest.TestCase):
    def test_observable_state_ignores_unrelated_features(self):
        X=np.array([[99,1,0],[22,1,1],[11,0,2]],float)
        np.testing.assert_array_equal(availability_state(X),[0,1,2])
        X[:,0]=[-100,1000,0]
        np.testing.assert_array_equal(availability_state(X),[0,1,2])

    def test_zero_correction_is_exact_anchor(self):
        base=np.arange(12).reshape(4,3).astype(float)
        np.testing.assert_array_equal(correction(base,base+100,np.zeros_like(base,int),[0,0,0]),base)

    def test_gamma_fallback_and_state_advantage(self):
        cfg=json.loads((ROOT/"config.json").read_text())["market"]
        anchor=np.ones((4,200))
        bad=anchor+1
        state=np.zeros_like(anchor,int)
        gamma,_=choose_gamma(anchor,bad,state,np.zeros(200),cfg,True,True)
        np.testing.assert_array_equal(gamma,[0,0,0])
        candidate=np.zeros_like(anchor)
        candidate[2]=2
        state[1]=1
        state[2]=2
        g,_=choose_gamma(anchor,candidate,state,np.zeros(200),cfg,True,True)
        self.assertGreater(g[0],0)
        self.assertEqual(g[2],0)


class SignalTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(21)
        self.prior=rng.dirichlet(np.ones(4))
        self.release=rng.dirichlet(np.ones(3))
        self.raw=rng.dirichlet(np.ones(4),size=3)

    def test_soft_zero_prior_is_exact_raw(self):
        J,_=soft_joint(self.prior,self.release,self.raw,0,4)
        np.testing.assert_allclose(J,self.release[:,None]*self.raw,atol=0,rtol=0)

    def test_hard_row_is_preserved_and_support_positive(self):
        J,diag=soft_joint(self.prior,self.release,self.raw,1,"hard")
        np.testing.assert_allclose(J.sum(1),self.release,atol=1e-14,rtol=0)
        self.assertGreater(J.min(),0)
        self.assertLess(diag["dual_gradient_error"],2e-6)

    def test_soft_dual_matches_independent_primal_solver(self):
        lam0,lamr=.7,2.
        J,_=soft_joint(self.prior,self.release,self.raw,lam0,lamr)
        def primal(v):
            j=v.reshape(self.raw.shape); r=j.sum(1); c=j.sum(0)
            cost=np.sum(j*np.log(j/(r[:,None]*self.raw)))
            cost+=lamr*np.sum(r*np.log(r/self.release))+lam0*np.sum(c*np.log(c/self.prior))
            grad=np.log(j/(r[:,None]*self.raw))
            grad+=lamr*(np.log(r/self.release)+1)[:,None]
            grad+=lam0*(np.log(c/self.prior)+1)[None,:]
            return cost,grad.ravel()
        initial=(self.release[:,None]*self.raw).ravel()
        reference=minimize(primal,initial,jac=True,method="SLSQP",
            bounds=[(1e-12,1)]*len(initial),
            constraints={"type":"eq","fun":lambda x:x.sum()-1,"jac":lambda x:np.ones_like(x)},
            options={"ftol":1e-12,"maxiter":1000})
        self.assertTrue(reference.success)
        self.assertLess(abs(primal(J.ravel())[0]-reference.fun),1e-8)

    def test_separate_row_penalty_changes_rows(self):
        low,_=soft_joint(self.prior,self.release,self.raw,4,.25)
        high,_=soft_joint(self.prior,self.release,self.raw,4,"hard")
        self.assertGreater(np.abs(low.sum(1)-high.sum(1)).max(),1e-3)

    def test_marginal_gap_bound(self):
        J,_=soft_joint(self.prior,self.release,self.raw,1,.25)
        row=J.sum(1); col=J.sum(0); children=J/row[:,None]
        lhs=np.abs(self.release@children-self.prior).sum()
        rhs=np.abs(row-self.release).sum()+np.abs(col-self.prior).sum()
        self.assertLessEqual(lhs,rhs+1e-12)

    def test_zero_support_is_rejected(self):
        raw=self.raw.copy(); raw[0,0]=0
        with self.assertRaises(ValueError):
            soft_joint(self.prior,self.release,raw,1,1)

    def test_equal_smoothing_joint_identity_and_no_test_calibration(self):
        cfg=json.loads((ROOT/"config.json").read_text())["signal"]
        generation=dict(cfg,development_episodes=cfg["smoothing_selection_episodes"]+
            cfg["calibration_fit_episodes"]+cfg["calibration_selection_episodes"])
        data=old.synthetic_signal(99123,generation)
        indices=interval_indices(cfg)
        arrays,settings=fit_arrays(data,cfg,indices)
        self.assertLess(settings["raw_joint_final_conditional_max_difference"],1e-12)
        calibrated,chosen=calibrate_marginals(arrays,data,indices,cfg)
        changed=[v.copy() for v in data]
        changed[1][indices["test"]]=(changed[1][indices["test"]]+3)%cfg["target_bins"]
        changed[2][indices["test"]]=(changed[2][indices["test"]]+1)%cfg["release_events"]
        other,other_chosen=calibrate_marginals(arrays,changed,indices,cfg)
        self.assertEqual(chosen,other_chosen)
        for key in ("p0","rho1","rho2"):
            np.testing.assert_array_equal(calibrated[key],other[key])
        hard=reconcile_tree(calibrated,cfg)
        self.assertLess(hard["diagnostics"]["issued_prior_coherence_error"],2e-11)
        gen=tree_from_joint(arrays["generative_joint"])
        self.assertLess(gen["diagnostics"]["issued_prior_coherence_error"],1e-12)

    def test_existing_ledger_contract(self):
        ledger=old.ReleaseLedger(self.prior,"target","v2")
        first=ledger.update("e1",1,self.release,self.raw,"target","v2","digest")
        second=ledger.update("e1",1,self.release,self.raw,"target","v2","digest")
        np.testing.assert_array_equal(first,second)
        with self.assertRaises(ValueError):
            ledger.update("e1",2,self.release,self.raw,"target","v2","digest")
        with self.assertRaises(ValueError):
            ledger.update("e2",1,self.release,self.raw,"different","v2","digest")


class ProtocolTests(unittest.TestCase):
    def test_lock_and_chronology(self):
        self.assertEqual(len(check_lock()),2)
        cfg=json.loads((ROOT/"config.json").read_text())["signal"]
        values=list(interval_indices(cfg).values())
        for a,b in zip(values,values[1:]):
            self.assertLess(a.max(),b.min())


if __name__=="__main__":
    unittest.main(verbosity=2)
