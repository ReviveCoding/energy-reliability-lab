import unittest,json
import numpy as np
from methods import HERE,v9,gate,make_decisions
class Tests(unittest.TestCase):
    def setUp(self):
        self.c=json.loads((HERE/'protocol.json').read_text());self.cfg=self.c['market'];n=96
        self.B=np.ones((4,n));self.d=np.full((4,n),.2);self.state=np.broadcast_to(np.array([0,1,2,0])[:,None],(4,n));self.y=np.zeros(n);self.ix=np.arange(n);self.prior=np.ones(3)
    def test_original_identity(self):
        a,_,_=gate(self.B,self.d,self.state,self.y,self.ix,self.cfg,self.prior,False,False)
        b,_=v9.grid_gamma(self.B,self.d,self.state,self.y,self.ix,self.cfg,'Wh_mae',True,True,self.prior)
        np.testing.assert_array_equal(a,b)
    def test_harmful_prior_rejected(self):
        a,_,_=gate(self.B,self.d,self.state,self.y,self.ix,self.cfg,self.prior,False,False)
        b,log,_=gate(self.B,self.d,self.state,self.y,self.ix,self.cfg,self.prior,True,False)
        self.assertTrue(np.any(a>0));np.testing.assert_array_equal(b,np.zeros(3))
    def test_zero_direction_fallback(self):
        for eligible in [False,True]:
            for info in [False,True]:
                a,_,_=gate(self.B,np.zeros_like(self.d),self.state,self.y,self.ix,self.cfg,self.prior,eligible,info);np.testing.assert_array_equal(a,np.zeros(3))
    def test_eligibility_nonzero(self):
        a,log,_=gate(self.B,-self.d,self.state,self.y,self.ix,self.cfg,self.prior,True,True)
        self.assertTrue(all(r['current_evidence_score']<0 for r in log if r['gamma']>0))
    def test_probability_scale_invariance(self):
        _,a,_=gate(self.B,self.d,self.state,self.y,self.ix,self.cfg,self.prior,False,True)
        cfg=dict(self.cfg,path_probabilities=[.4,.2,.2,.2])
        _,b,_=gate(self.B,self.d,self.state,self.y,self.ix,cfg,self.prior,False,True)
        for r,s in zip(a,b):self.assertAlmostEqual(r['prior_coefficient'],s['prior_coefficient'],places=12)
    def test_constant_shift_does_not_fix_argmin(self):
        _,_,curve=gate(self.B,self.d,self.state,self.y,self.ix,self.cfg,self.prior,False,False)
        for s in range(3):
            a=[r for r in curve if r['state']==s];values=np.array([r['total_score'] for r in a]);self.assertEqual(np.argmin(values),np.argmin(values-values[0]))
    def test_test_targets_cannot_change_decisions(self):
        n=len(self.y);cfg=self.cfg;sel=np.arange(0,32);ga=np.arange(32,64)
        a,_,_=make_decisions(self.B,-self.d,self.state,self.y,sel,ga,cfg)
        y=self.y.copy();y[64:]=999999
        b,_,_=make_decisions(self.B,-self.d,self.state,y,sel,ga,cfg)
        for k in a:np.testing.assert_array_equal(a[k][1],b[k][1])
    def test_seed_disjoint(self):self.assertFalse(set(self.c['final_seeds'])&set(self.c['development_seeds']+self.c['debug_seeds']))
if __name__=='__main__':unittest.main()
