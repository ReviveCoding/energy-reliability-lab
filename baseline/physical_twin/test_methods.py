import unittest
from dataclasses import FrozenInstanceError
import numpy as np
import physical
import twin


class PhysicalTests(unittest.TestCase):
    def test_nullspace_preserves_all_anchor_horizons(self):
        _,_,_,phi,n=physical.anchor_system()
        z=np.random.default_rng(1).normal(size=n.shape[1])
        self.assertLess(np.max(np.abs(phi@n@z)),1e-11)

    def test_unrepairable_floor_and_zero_edit_space(self):
        result=physical.mechanism_checks()
        self.assertAlmostEqual(result["conflicting_response_floor"],2)
        self.assertEqual(result["full_rank_anchor_editable_dimension"],0)

    def test_entire_control_trajectory_feasible(self):
        rng=np.random.default_rng(23)
        bank=physical.make_bank(rng,200,hot=True)
        for control in (bank.u0,bank.u1):
            for degraded in (False,True):
                states=physical.simulator(bank.s0,bank.temperature,control,degraded)
                self.assertGreaterEqual(states.min(),1-1e-10)
                self.assertLessEqual(states.max(),9+1e-10)
            self.assertLessEqual(np.max(np.abs(control)),3+1e-10)

    def test_cap_projection_keeps_feasible_anchor_outputs(self):
        s,t,u,phi,n=physical.anchor_system()
        base=physical.baseline(s,u)
        repaired=base+(phi@n@np.ones(n.shape[1])).reshape(base.shape)
        np.testing.assert_allclose(np.clip(repaired,0,10),base,atol=1e-11)


class TwinTests(unittest.TestCase):
    def test_issuance_frozen(self):
        item=twin.IssuedInterval(0,0,-1,1)
        with self.assertRaises(FrozenInstanceError):
            item.lower=-2

    def test_duplicate_permutation_and_telescope(self):
        r=twin.mechanism_checks()
        for key,value in r.items():
            if key!="immutable_interval":
                self.assertLess(value,1e-13)
        self.assertTrue(r["immutable_interval"])

    def test_invalid_probability_rejected(self):
        ledger=twin.ReplacementLedger()
        ledger.issue(twin.IssuedInterval(0,0,-1,1))
        with self.assertRaises(ValueError):
            ledger.replace(0,"bad",1,1.1)

    def test_conflicting_event_payload_rejected(self):
        ledger=twin.ReplacementLedger()
        ledger.issue(twin.IssuedInterval(0,0,-1,1))
        ledger.replace(0,"event",1,0.4)
        with self.assertRaises(ValueError):
            ledger.replace(0,"event",1,0.5)
        with self.assertRaises(KeyError):
            ledger.replace(99,"unknown",1,0.5)
        with self.assertRaises(ValueError):
            ledger.replace(0,"bad_stage",-1,0.5)

    def test_synthetic_calibration_maturity_gap(self):
        cal,y,_,_=twin.synthetic_track(0,maturity_gap=24)
        adjacent_cal,adjacent,_,_=twin.synthetic_track(0,maturity_gap=0)
        np.testing.assert_allclose(cal,adjacent_cal)
        np.testing.assert_allclose(y[:-24],adjacent[24:])
        self.assertEqual(len(y),1600)

    def test_pending_finite_identity(self):
        config={"alpha":0.2,"eta_normalized_units":0.06,
          "minimum_width":0.05,"risk_window":80,"release_lags":[2,8,24],
          "maturity_lag":24,"risk_refit_period":24}
        rng=np.random.default_rng(22)
        cal=rng.normal(size=100)
        history=np.column_stack([cal+rng.normal(size=100)*0.6,cal+rng.normal(size=100)*0.2])
        y=rng.normal(size=81)
        releases=np.column_stack([y+rng.normal(size=81)*0.6,y+rng.normal(size=81)*0.2])
        result,_,_=twin.run_stream(cal,history,y,releases,config,"learned_risk","replacement")
        self.assertLess(result["finite_identity_error"],1e-12)
        self.assertLess(result["max_accounting_error"],1e-12)
        self.assertLess(result["drained_accounting_error"],1e-12)


if __name__=="__main__":
    unittest.main()
