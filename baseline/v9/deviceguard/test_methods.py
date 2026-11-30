from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import sys
sys.dont_write_bytecode=True
import copy,json,unittest
import numpy as np
from methods import HERE,v8,v6,choose_all,ARMS,digest_arrays


def fixture():
    c=json.loads((HERE/'protocol.json').read_text())
    shape=(3,1,1,4);n=12;state=np.repeat(np.arange(3),4)
    score=np.array([np.linspace(.1,2,n),np.linspace(.2,2.8,n)])
    meta=dict(shape=shape,state=state,base_score=score,eligible=np.ones((2,n),bool),priority=np.arange(n),
        sensitivity=np.ones(n),query_gain=np.ones((2,n)),query_mean=np.zeros((2,n)),
        channel_x=np.zeros((n,6)),multiplier_x=np.column_stack((np.eye(3)[state],np.zeros(n))))
    coherent=dict(q=np.array([[.3,.6,1.],[.2,.7,.9]]),a=np.ones((2,3)),b=np.ones((2,3)))
    structured=dict(channel=np.zeros(6),multiplier=np.array([1.,1.,1.,0.]),gain_scale=np.ones((2,3)))
    receipt=dict(total_upfront_cost=2.)
    qd=dict(readings=[np.linspace(-.5,.8,n).reshape(shape),np.linspace(-.7,1.2,n).reshape(shape)],
        arrival=np.zeros((2,n)),deadline=np.ones(n))
    return c,meta,coherent,structured,receipt,qd


class Invariants(unittest.TestCase):
    def test_same_mask_updater_factorial(self):
        c,m,q,s,r,qd=fixture();arms=choose_all(m,q,s,r,c,1.,.02)
        np.testing.assert_array_equal(arms['paid_old_fitted'][0],arms['paid_old_coherent'][0])
        np.testing.assert_array_equal(arms['paid_new_fitted'][0],arms['paid_new_coherent'][0])

    def test_fast_only_and_cost_caps(self):
        c,m,q,s,r,qd=fixture();cost=np.array([1.,3.])
        for budget in [.5,1.,2.]:
            for price in [0.,.02,10.]:
                for name,(choice,_,upfront) in choose_all(m,q,s,r,c,budget,price).items():
                    self.assertLessEqual(cost[choice[choice>=0]].sum()+upfront,int(np.floor(12*budget)))
                    if name=='paid_new_coherent_fast':self.assertFalse(np.any(choice==1))

    def test_no_target_or_query_reading_access_in_choice(self):
        c,m,q,s,r,qd=fixture();first=choose_all(m,q,s,r,c,1.,.02)
        poisoned=dict(m,future_target=np.full(12,1e30),query_readings=np.full((2,12),-1e30))
        second=choose_all(poisoned,q,s,r,c,1.,.02)
        for key in first:np.testing.assert_array_equal(first[key][0],second[key][0])

    def test_updater_identity_and_zero_limit(self):
        c,m,q,s,r,qd=fixture();shape=m['shape'];base=np.full(shape,.2);y=np.full(shape[1:],.1)
        choice=np.zeros(12,int)
        one=dict(q=q['q']*0+1,a=q['a'],b=q['b']);zero=dict(q=q['q']*0,a=q['a'],b=q['b'])
        fitted,_=v8.evaluate(base,y,m,qd,choice,c,'fitted')
        equal,_=v8.evaluate(base,y,m,qd,choice,c,'coherent',coherent_model=one)
        nul,_=v8.evaluate(base,y,m,qd,choice,c,'coherent',coherent_model=zero)
        self.assertEqual(fitted['mse_mean'],equal['mse_mean'])
        self.assertAlmostEqual(nul['mse_mean'],.01)
        self.assertEqual(nul['actual_deployment_cost'],12)

    def test_v8_sensitivity_decisions_exact(self):
        c,m,q,s,r,qd=fixture();got=choose_all(m,q,s,r,c,1.,.02)['sensitivity_optional'][0]
        expected=v6.actions(m['base_score'],m,np.array([1.,3.]),12,.02,0.,'total_cap')
        np.testing.assert_array_equal(got,expected)

    def test_purchase_threshold_and_eligibility(self):
        c,m,q,s,r,qd=fixture();m=copy.deepcopy(m);m['eligible'][:,::2]=False
        for choice,_,_ in choose_all(m,q,s,r,c,1.,.02).values():self.assertTrue((choice[::2]<0).all())
        for choice,_,_ in choose_all(m,q,s,r,c,1.,100.).values():self.assertTrue((choice<0).all())

    def test_actions_do_not_mutate_models(self):
        c,m,q,s,r,qd=fixture();before=digest_arrays(q['q'],q['a'],q['b'],m['eligible'],m['base_score'])
        choose_all(m,q,s,r,c,1.,.02)
        self.assertEqual(before,digest_arrays(q['q'],q['a'],q['b'],m['eligible'],m['base_score']))


if __name__=='__main__':unittest.main(verbosity=2)
