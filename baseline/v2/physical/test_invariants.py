"""Tests for preservation, accounting of information, and diagnostic mechanics."""
import json
from pathlib import Path
import unittest
import numpy as np
from scipy.stats import norm
import model
import original_reference as ref


class PhysicalInvariants(unittest.TestCase):
    def setUp(self):
        self.config=json.loads(Path(__file__).with_name("protocol.json").read_text())
        self.sa,self.ta,self.ua,self.pa,self.ns=ref.anchor_system()

    def test_original_response_basis_is_unchanged(self):
        bank=ref.make_bank(np.random.default_rng(981),20)
        np.testing.assert_allclose(model.response_basis(bank,self.ns,"original"),
                                   ref.response_features(bank)@self.ns,atol=1e-13)

    def test_area_zero_and_predictions_preserved_at_every_anchor_prefix(self):
        np.testing.assert_array_equal(model.area_feature(self.ua),np.zeros_like(self.ua))
        z=np.random.default_rng(982).normal(size=self.ns.shape[1]+1)
        correction=model.basis(self.sa,self.ta,self.ua,self.ns,"area")@z
        self.assertLess(np.abs(correction).max(),1e-12)
        self.assertLess(np.abs(0.25*correction).max(),1e-12)

    def test_known_anchor_operating_band_conflict_is_explicit(self):
        energy=ref.baseline(self.sa,self.ua)
        self.assertAlmostEqual(energy[-1,-1],9.464)
        self.assertGreater(int((energy>9).sum()),0)

    def test_witness_is_invisible_to_original_but_visible_to_area(self):
        for bank in model.witnesses(self.config).values():
            d=model.response_basis(bank,self.ns,"original")
            self.assertLess(np.linalg.norm(d),1e-12)
            self.assertGreater(abs(model.response_basis(bank,self.ns,"area")[0,-1]),1)
            self.assertAlmostEqual(float(ref.baseline(bank.s0,bank.u1)[0,-1]
                -ref.baseline(bank.s0,bank.u0)[0,-1]),0.0,places=12)

    def test_witness_controls_are_feasible_for_worst_efficiency_bounds(self):
        for bank in model.witnesses(self.config).values():
            for u in (bank.u0,bank.u1):
                low=5+np.cumsum(ref.DT*(0.8*np.maximum(u,0)-np.maximum(-u,0)/0.8),axis=1)
                high=5+np.cumsum(ref.DT*(0.98*np.maximum(u,0)-np.maximum(-u,0)/0.98),axis=1)
                self.assertGreaterEqual(low.min(),1-1e-12)
                self.assertLessEqual(high.max(),9+1e-12)
                self.assertLessEqual(np.abs(u).max(),3)

    def test_factorial_controls_and_initial_states_are_matched(self):
        source=ref.make_bank(np.random.default_rng(983),20)
        for name,(bank,degraded) in model.factorial_banks(source).items():
            np.testing.assert_array_equal(bank.s0,source.s0)
            np.testing.assert_array_equal(bank.u0,source.u0)
            np.testing.assert_array_equal(bank.u1,source.u1)
            if "temperature" in name:
                self.assertGreaterEqual(bank.temperature.min(),33)
                self.assertLessEqual(bank.temperature.max(),43)

    def test_calibration_guard_retains_no_repair_option(self):
        h=np.linspace(0.1,1,128)
        good=model.calibrate_mse_guard(h,h,[0,.25,.5,.75,1])
        harmful=model.calibrate_mse_guard(h,np.zeros_like(h),[0,.25,.5,.75,1])
        self.assertGreater(good.shrink,0)
        self.assertEqual(harmful.shrink,0)
        self.assertLess(good.selected_upper_mse_difference,0)

    def test_loss_difference_identity(self):
        h=np.array([.2,-.3,.1]);r=np.array([.1,.2,-.4]);a=.25
        np.testing.assert_allclose((r-a*h)**2-r*r,a*a*h*h-2*a*h*r)

    def test_known_sigma_power_and_required_sample_count(self):
        self.assertAlmostEqual(model.known_sigma_power(0,.04,16,.05),.05)
        needed=model.minimum_repetitions_for_power(.009781638,.04,.05,.8)
        self.assertGreater(needed,32)
        self.assertGreaterEqual(model.known_sigma_power(.009781638,.04,needed,.05),.8)
        self.assertLess(model.known_sigma_power(.009781638,.04,needed-1,.05),.8)

    def test_query_selection_is_unique_and_has_shared_start(self):
        rng=np.random.default_rng(984)
        x=rng.normal(size=(40,4));design=rng.normal(size=(30,4))
        for selector in ("uniform","ted"):
            ids=model.select_queries(x,design,16,[2,7],selector,rng,.04)
            self.assertEqual(len(set(ids.tolist())),16)
            np.testing.assert_array_equal(ids[:2],[2,7])


if __name__=="__main__":
    unittest.main()
