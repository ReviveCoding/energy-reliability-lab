"""Information-boundary and delayed aggregation contracts."""
import unittest
import numpy as np
from methods import delayed_hedge, VARIANTS, floor_weights, zero_correction

class Contracts(unittest.TestCase):
    def setUp(self):
        self.n=130
        self.origin=np.arange(self.n)
        self.y=2+np.sin(self.origin/9)
        self.state=np.tile(np.arange(self.n)%3,(4,1))
        self.pred={'legacy_full':np.full((4,self.n),2.),
                   'v11_input':np.tile(2+.3*np.sin(self.origin/12),(4,1)),
                   'residual_endpoint':np.tile(2+.6*np.sin(self.origin/10),(4,1))}
        self.te=np.arange(40,self.n)
        self.gate=np.arange(10,34)
    def runv(self,y=None,pred=None,variant=None):
        return delayed_hedge(self.pred if pred is None else pred,self.y if y is None else y,
          self.state,self.origin,self.te,self.gate,[.85,.05,.05,.05],6,VARIANTS[-1] if variant is None else variant)
    def test_future_labels_cannot_change_past_issue(self):
        a=self.runv()[0]
        y=self.y.copy();y[78:]=1e8
        b=self.runv(y)[0]
        np.testing.assert_array_equal(a[:,:44],b[:,:44])
        self.assertGreater(np.max(abs(a[:,45:]-b[:,45:])),0)
    def test_delayed_boundary(self):
        _,_,events,d=self.runv()
        self.assertTrue(d['update_maturity_passed'])
        self.assertTrue((events[:,2]<=events[:,3]).all())
        self.assertEqual(events[0,3],46)
        self.assertEqual(d['updated_origins'],84)
    def test_all_variants_anchor_floor(self):
        for v in VARIANTS:
            q,logs,events,d=self.runv(variant=v)
            self.assertGreaterEqual(d['minimum_anchor_weight'],.2-1e-14)
            self.assertTrue(np.isfinite(q).all())
            self.assertTrue(d['origin_updates_unique'])
    def test_exact_zero(self):
        x=np.array([1.,2.]);z=np.array([np.inf,np.nan])
        np.testing.assert_array_equal(zero_correction(x,z,0),x)
    def test_invalid_weights_fall_back(self):
        np.testing.assert_array_equal(floor_weights([np.nan,0,0,0]),[1,0,0,0])
    def test_gate_must_be_matured(self):
        self.gate=np.arange(35,40)
        with self.assertRaises(ValueError): self.runv()
    def test_nonfinite_expert_legacy_fallback(self):
        p={k:v.copy() for k,v in self.pred.items()};p['residual_endpoint'][1,60]=np.nan
        q,_,_,d=self.runv(pred=p)
        self.assertEqual(q[1,20],p['legacy_full'][1,60])
        self.assertEqual(d['fallback_count'],1)
    def test_prediction_prefix_poisoning(self):
        p={k:v.copy() for k,v in self.pred.items()}
        for v in p.values():v[:,90:]=1e5
        np.testing.assert_array_equal(self.runv()[0][:,:50],self.runv(pred=p)[0][:,:50])

if __name__=='__main__':unittest.main()
