from __future__ import annotations
import json
from pathlib import Path
import unittest
import numpy as np
from scipy.special import softmax
from methods import (FiltrationModel, DelayedExpansion, make_releases, run_stream,
                     relative_score_vertices, project_hull, v2, v3)


class MechanismTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads((Path(__file__).parent/'protocol.json').read_text())
        self.rng = np.random.default_rng(8712)

    def test_duplicate_release_does_not_double_information(self):
        y = self.rng.normal(size=300)
        r = y+self.rng.normal(size=300)
        m = FiltrationModel(y, np.column_stack([r,r]))
        for x in [-2.,0.,1.4]:
            np.testing.assert_allclose(m.predict('one',2,[x,x]), m.predict('joint',2,[x,x]), atol=1e-12)

    def test_stage_one_cannot_read_second_release(self):
        y = self.rng.normal(size=300)
        r = self.rng.normal(size=(300,2))
        m = FiltrationModel(y,r)
        self.assertEqual(m.predict('joint',1,[.3,-100]),m.predict('joint',1,[.3,100]))

    def test_maturity_guards(self):
        m = FiltrationModel([0.,1.,2.], np.array([[0,1],[1,2],[2,3]]))
        with self.assertRaises(ValueError): m.append(9,[2,3],12,11)
        c = DelayedExpansion(.2)
        with self.assertRaises(ValueError): c.append([0,1],2,12,11)

    def test_exact_replacement_idempotence_and_stale_delivery(self):
        l = v3.LossLedger(2)
        l.issue(0)
        l.replace(0,'a',2,[3.,4.])
        np.testing.assert_equal(l.replace(0,'a',2,[3.,4.]),[0,0])
        l.replace(0,'old',1,[8.,9.])
        np.testing.assert_equal(l.total,[3,4])
        with self.assertRaises(ValueError): l.replace(0,'a',2,[1.,2.])
        l.replace(0,'final',4,[1.,2.])
        np.testing.assert_equal(l.total,[1,2])
        self.assertEqual(l.error(),0.)

    def test_known_zero_and_support_preserved(self):
        p = v3.Policy('tail_both_support', np.array([-2.,0.,2.]), self.cfg)
        lo, hi = p.issue(0,0.)
        self.assertEqual(lo,0.)
        for stage in (1,2):
            p.early(0,stage,-4.,.5)
            self.assertEqual(p.ledger.hints[0][0],0.)
        p.final(0,0.)
        self.assertEqual(p.ledger.hints[0][0],0.)
        self.assertGreaterEqual(hi,lo)

    def test_common_shift_has_identical_weights(self):
        losses=np.array([-3.,2.,5.,8.])
        np.testing.assert_allclose(softmax(-losses),softmax(-(losses+500)),atol=1e-14)

    def test_valid_posterior_projection_is_noop(self):
        b=np.array([[0.,1.],[.2,2.],[.3,1.3]])
        vertices=relative_score_vertices(b,.2,0.,np.inf)
        scores=v3.expected_interval_score(-.3,.8,b[:,0],b[:,1],.2,0.)
        h=scores-scores[0]
        p,kkt=project_hull(h,vertices)
        np.testing.assert_allclose(p,h,atol=2e-6)
        self.assertLess(kkt,1e-5)

    def test_projection_single_issue_error_bound(self):
        b=np.array([[0.,1.],[.2,2.],[.3,1.3]])
        vertices=relative_score_vertices(b,.2,.5,1.)
        h=np.array([0.,-8.,10.])
        p,kkt=project_hull(h,vertices)
        for y in np.linspace(.5,1,21):
            d=v2.interval_score(y,b[:,0],b[:,1],.2);d-=d[0]
            self.assertLessEqual(np.sum((p-d)**2)+np.sum((p-h)**2),np.sum((h-d)**2)+1e-7)

    def test_common_alpha_required(self):
        with self.assertRaises(ValueError): relative_score_vertices([[0,1],[1,2]],[.2,.3])

    def test_pointwise_improvement_does_not_imply_sum_improvement(self):
        h=np.array([2.,-2.]);p=np.array([1.,-2.])
        self.assertTrue(np.all(p*p<=h*h))
        self.assertGreater(p.sum()**2,h.sum()**2)

    def test_future_targets_cannot_change_early_intervals(self):
        cal=self.rng.normal(size=60)
        y=self.rng.normal(size=65)
        cr,r=make_releases(cal,y,23,self.cfg,'independent')
        a=run_stream(cal,cr,y,r,self.cfg)[-1]
        changed=y.copy();changed[13:]+=10.
        b=run_stream(cal,cr,changed,r,self.cfg)[-1]
        for name in a:
            np.testing.assert_equal(a[name][:37],b[name][:37])

    def test_calibrator_does_not_modify_base_or_prior_output(self):
        c=DelayedExpansion(.2,10,1)
        base=np.array([0.,1.]);saved,q=c.expand(base,0.)
        c.append(base,3.,1,1)
        newer,q=c.expand(base,0.)
        np.testing.assert_equal(base,[0.,1.]);np.testing.assert_equal(saved,[0.,1.])
        self.assertGreater(newer[1],saved[1]);self.assertEqual(newer[0],0.)


if __name__=='__main__': unittest.main()
