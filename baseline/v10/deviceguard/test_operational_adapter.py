import unittest,json
import numpy as np
from methods import HERE,decisions
from operational_adapter import plan_with_paid_audit
class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.c=json.loads((HERE/'protocol.json').read_text());self.n=4000
        self.meta=dict(base_score=np.full((2,self.n),.2),eligible=np.ones((2,self.n),bool),priority=np.arange(self.n),state=np.ones(self.n,int))
    def callback(self):
        rows=[]
        for h in range(self.c['v10']['audit_households']):
            for s in [1,2]:
                for q in range(4):rows.append(dict(household_index=h,state=s,window=0,case=(s-1)*4+q,query_cost=1.,base_score=1.,fitted_actual_gain=1.,arrival_time=.25,deadline=1.,label_arrival_clock=8.))
        return rows,dict(total_upfront_cost=len(rows)*3.,deployment_launch_clock=9.)
    def test_reject_never_collects_or_reads_evidence(self):
        meta=dict(self.meta,base_score=np.zeros_like(self.meta['base_score']));calls=[]
        def forbidden():calls.append(1);raise AssertionError('unpaid collection called')
        result=plan_with_paid_audit(meta,meta,self.c,.5,.02,forbidden)
        self.assertEqual(calls,[]);self.assertIsNone(result['evidence']);self.assertTrue(np.all(result['choice']==-1));self.assertEqual(result['upfront_total_cost'],0)
    def test_accept_collects_exactly_once_and_budgets(self):
        calls=[]
        def collect():calls.append(1);return self.callback()
        result=plan_with_paid_audit(self.meta,self.meta,self.c,.5,.02,collect)
        self.assertEqual(calls,[1]);self.assertLessEqual(result['upfront_total_cost']+np.sum(result['choice']>=0),2000)
    def test_does_not_use_unmatured_labels(self):
        def wrong():
            rows,receipt=self.callback();receipt['deployment_launch_clock']=7.;return rows,receipt
        with self.assertRaises(AssertionError):plan_with_paid_audit(self.meta,self.meta,self.c,.5,.02,wrong)
    def test_same_locked_candidate_choice(self):
        result=plan_with_paid_audit(self.meta,self.meta,self.c,.5,.02,self.callback)
        # Original comparison function also computes the legacy reference, so
        # provide that reference's explicit historical (not current) pilot.
        old=dict(q=np.zeros((2,3)),a=np.zeros((2,3)),b=np.zeros((2,3)))
        res=decisions(self.meta,self.meta,result['evidence'],result['receipt'],old,dict(total_upfront_cost=0.),self.c,.5,.02)
        np.testing.assert_array_equal(result['choice'],res['audit_gate_mean'][0])
if __name__=='__main__':unittest.main()
