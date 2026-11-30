import unittest,json,inspect
import numpy as np
from methods import HERE,audit_worst_cost,audit_evidence,source_screen,decisions,collect_current_audit,fast_actions,v6
class Tests(unittest.TestCase):
    def setUp(self):self.c=json.loads((HERE/'protocol.json').read_text())
    def test_cost(self):self.assertEqual(audit_worst_cost(self.c),self.c['v10']['audit_households']*24)
    def test_ratio_positive(self):
        rows=[dict(household_index=h,state=s,base_score=1.,fitted_actual_gain=1.) for h in range(8) for s in [1,2] for _ in range(4)]
        e,d=audit_evidence(rows,self.c);self.assertEqual(e[1],(1.,0.));self.assertTrue(all(r['lower_heuristic']==1 for r in d))
    def test_ratio_negative(self):
        rows=[dict(household_index=h,state=s,base_score=1.,fitted_actual_gain=-1.) for h in range(8) for s in [1,2] for _ in range(4)]
        e,d=audit_evidence(rows,self.c);self.assertEqual(e[2],(-1.,0.))
    def test_no_test_or_condition_argument(self):
        args=list(inspect.signature(decisions).parameters)
        self.assertNotIn('y',args);self.assertNotIn('condition',args);self.assertNotIn('test',args)
    def test_final_dev_disjoint(self):self.assertFalse(set(self.c['final_seeds'])&set(self.c['development_seeds']+self.c['debug_seeds']))
    def test_null_source_rejects(self):
        n=4000;meta=dict(base_score=np.zeros((2,n)),eligible=np.ones((2,n),bool),priority=np.arange(n))
        self.assertFalse(source_screen(meta,self.c,.5,.02,n))
    def test_exact_fast_vectorization(self):
        rng=np.random.default_rng(99961017);n=80
        for rep in range(5):
            score=rng.integers(0,8,(2,n))/10.;meta=dict(eligible=np.stack([rng.random(n)>.2,np.zeros(n,bool)]),priority=rng.permutation(n))
            for cap in [0,10,50,100]:
                a=fast_actions(score,meta,cap,.2,3.5);b=v6.actions(score,meta,np.array([1,3]),cap,.2,3.5,'total_cap')
                if a is None:self.assertIsNone(b)
                else:np.testing.assert_array_equal(a,b)
    def test_rejecting_screen_does_not_read_unpaid_data(self):
        n=4000;meta=dict(base_score=np.zeros((2,n)),eligible=np.ones((2,n),bool),priority=np.arange(n),state=np.ones(n,int))
        out=decisions(meta,meta,None,None,None,None,self.c,.5,.02)
        for name,(choice,_,cost,screen,_) in out.items():
            if name.startswith('audit_') or name=='v8_screened_coherent':
                self.assertFalse(screen);self.assertEqual(cost,0);self.assertTrue(np.all(choice==-1))
    def test_late_shift_contract(self):
        s=self.c['v10']['scenarios']['after_current_audit_shift'];self.assertEqual(s['audit_family'],'ar1');self.assertEqual(s['test_family'],'ar2')
    def test_audit_materialization_precedes_launch(self):
        src=inspect.getsource(collect_current_audit);self.assertIn("label_arrival_clock",src);self.assertIn("deployment_launch_clock",src)
if __name__=='__main__':unittest.main()
