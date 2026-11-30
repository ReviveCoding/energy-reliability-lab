import unittest,json,copy
import numpy as np
from methods import actual_gain,expected_positive,row_receipt,fit_gain,predict_gain,source_screen,MaturedMonitor,HERE

class Contracts(unittest.TestCase):
    def test_paired_identity(self):
        rng=np.random.default_rng(12);y,f,d=rng.normal(size=(3,100))
        np.testing.assert_allclose(actual_gain(y-f,d),(y-f)**2-(y-f-d)**2,rtol=1e-12,atol=1e-12)
    def test_label_deduplication(self):
        c=json.loads((HERE/'protocol.json').read_text());r=dict(household_id='h',window=0,case=0,query_cost=1.,label_arrival_clock=20.)
        receipt=row_receipt([r,r],c);self.assertEqual(receipt['queries'],2);self.assertEqual(receipt['unique_labels'],1);self.assertEqual(receipt['total_upfront_cost'],4.)
    def test_information_value_nonnegative_before_cost(self):
        for m in [-2.,0.,2.]:self.assertGreaterEqual(expected_positive(m,.5)+1e-12,max(m,0.))
    def test_gain_learner_does_not_accept_raw_test(self):
        c=json.loads((HERE/'protocol.json').read_text());rows=[]
        for s in (1,2):
            for h in range(8):
                for g in range(s*4,s*4+4):
                    row=dict(state=s,group=g,household_id=str(h),fitted_actual_gain=.2,base_score=1.)
                    row.update({f'x{j}':(1. if j<2 else .1*h) for j in range(6)});rows.append(row)
        model=fit_gain(rows,c);self.assertEqual(set(model),{1,2});self.assertEqual(model[1]['n_rows'],32)
    def test_metadata_screen_never_buys_normal_or_slow(self):
        c=json.loads((HERE/'protocol.json').read_text());m=dict(base_score=np.ones((2,12))*100.,eligible=np.ones((2,12),bool),state=np.zeros(12,int),priority=np.arange(12))
        self.assertFalse(source_screen(m,c,1.,.02,12,0.))
    def test_source_cost_is_not_ignored(self):
        c=json.loads((HERE/'protocol.json').read_text());m=dict(base_score=np.ones((2,12))*.01,eligible=np.ones((2,12),bool),state=np.ones(12,int),priority=np.arange(12))
        self.assertFalse(source_screen(m,c,1.,.02,12,0.))
    def test_maturity_strict_and_only_requested(self):
        c=json.loads((HERE/'protocol.json').read_text());shape=(3,1,1,1);m=dict(shape=shape,state=np.arange(3),group=np.array([0,4,8]),base_score=np.ones((2,3)),age=np.ones(3)*9,channel_x=np.zeros((3,6)),sensitivity=np.ones(3),query_gain=np.ones((2,3)),query_mean=np.zeros((2,3)))
        q=dict(readings=[np.ones(shape),np.ones(shape)],cutoff=np.ones(3)*10,target=np.ones(3)*16,arrival=np.ones((2,3))*10.25,deadline=np.ones(3)*11)
        base=np.zeros(shape);y=np.ones((1,1,1));mon=MaturedMonitor(m,q,base,y,c,0.)
        mon.request([1],np.array([-1,0,-1]),10.);self.assertEqual(mon.query_extra,0.);self.assertEqual(mon.label_cost,2.)
        self.assertEqual(mon.settle(18.),[]);self.assertEqual(len(mon.settle(19.)),1);self.assertEqual(mon.rows[0]['position'],1)
        self.assertEqual(mon.rows[0]['fitted_actual_gain'],1.)
    def test_monitor_query_single_charge(self):
        c=json.loads((HERE/'protocol.json').read_text());shape=(3,1,1,1);m=dict(shape=shape,state=np.arange(3),group=np.array([0,4,8]),base_score=np.ones((2,3)),age=np.ones(3)*9,channel_x=np.zeros((3,6)),sensitivity=np.ones(3),query_gain=np.ones((2,3)),query_mean=np.zeros((2,3)))
        q=dict(readings=[np.ones(shape),np.ones(shape)],cutoff=np.ones(3)*10,target=np.ones(3)*16,arrival=np.ones((2,3))*10.25,deadline=np.ones(3)*11)
        mon=MaturedMonitor(m,q,np.zeros(shape),np.ones((1,1,1)),c,0.);mon.request([1,2],np.array([-1,0,-1]),10.)
        self.assertEqual(mon.query_extra,1.);self.assertEqual(mon.label_cost,2.)
    def test_unrequested_target_never_used(self):
        c=json.loads((HERE/'protocol.json').read_text());shape=(3,1,1,1);m=dict(shape=shape,state=np.arange(3),group=np.array([0,4,8]),base_score=np.ones((2,3)),age=np.ones(3)*9,channel_x=np.zeros((3,6)),sensitivity=np.ones(3),query_gain=np.ones((2,3)),query_mean=np.zeros((2,3)))
        q=dict(readings=[np.full(shape,np.nan),np.full(shape,np.nan)],cutoff=np.ones(3)*10,target=np.ones(3)*16,arrival=np.ones((2,3))*10.25,deadline=np.ones(3)*11)
        mon=MaturedMonitor(m,q,np.zeros(shape),np.full((1,1,1),np.nan),c,0.);self.assertEqual(mon.settle(100.),[])

if __name__=='__main__':unittest.main(verbosity=2)
