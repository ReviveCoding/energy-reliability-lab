from __future__ import annotations
import copy,json,unittest
import numpy as np
from common import ROOT,check_lock,normalize
from market import state_of,correction,fit_anchor,moment_gamma,ratio_moment
from signal_offline import project_joint,budget_segment,generate_data,indices,fit_models,supplied_contract,build_tree,choose_offline_methods
from signal_online import ClockModel,generate_stream,replay

CONFIG=json.loads((ROOT/'config.json').read_text())

class MarketTests(unittest.TestCase):
    def test_frozen_protocol(self):
        self.assertEqual(len(check_lock()),2)

    def test_observable_state_only(self):
        X=np.array([[100,1,0],[-99,1,1],[12,0,0]],float)
        np.testing.assert_array_equal(state_of(X),[0,1,2])
        X[:,0]*=-1000
        np.testing.assert_array_equal(state_of(X),[0,1,2])

    def test_exact_zero_fallback(self):
        a=np.array([[2.,3.,-1.]]);b=np.array([[100.,-200.,5.]])
        np.testing.assert_array_equal(correction(a,b,np.array([[0,1,2]]),np.zeros(3)),a)

    def test_state_anchor_distinguishes_opposite_errors(self):
        y=np.zeros(12); state=np.array([[0]*4+[1]*4+[2]*4])
        nn=np.array([[0.]*4+[3.]*4+[0.]*4]);ridge=np.array([[3.]*4+[0.]*4+[3.]*4])
        weights,center=fit_anchor(nn,ridge,state,y,[1.],0.)
        np.testing.assert_allclose(weights,[0,1,0],atol=1e-12)
        pooled,_=fit_anchor(nn,ridge,state,y,[1.],1.)
        self.assertTrue(np.all(abs(pooled-center)<abs(weights-center)))

    def test_moment_null_and_aligned(self):
        cfg=CONFIG['market'];n=192
        state=np.repeat(np.arange(3)[None,:],n,axis=0).T
        anchor=np.ones((3,n));y=np.zeros(n)
        bad=np.full_like(anchor,2.);good=np.zeros_like(anchor)
        cfg={**cfg,'path_probabilities':[.8,.1,.1]}
        gamma,_=moment_gamma(anchor,bad,state,y,cfg)
        np.testing.assert_array_equal(gamma,np.zeros(3))
        gamma,_=moment_gamma(anchor,good,state,y,cfg)
        np.testing.assert_allclose(gamma,np.ones(3),atol=1e-12)

    def test_origin_cluster_does_not_multiply_effective_sample(self):
        v=np.tile(np.arange(100,dtype=float),(4,1));mask=np.ones_like(v,dtype=bool)
        mean,se,n=ratio_moment(v,mask,[.25]*4,10)
        single=ratio_moment(v[:1],mask[:1],[1.],10)
        np.testing.assert_allclose([mean,se,n],single)
        self.assertAlmostEqual(n,100.)

class SignalTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(909)
        self.prior=normalize(np.array([1.,2.,3.,4.]));self.release=normalize(np.array([1.,3.,2.]))
        self.K=normalize(self.rng.random((3,4))+.1)*self.release[:,None]

    def test_same_contract_joint_mixture(self):
        A,_,_=project_joint(self.K,self.prior,self.release)
        B,_,_=project_joint(self.rng.random((3,4))+.1,self.prior,self.release)
        J=.31*A+.69*B
        np.testing.assert_allclose(J.sum(0),self.prior,atol=2e-11)
        np.testing.assert_allclose(J.sum(1),self.release,atol=2e-11)

    def test_naive_conditional_mixture_counterexample(self):
        qg=np.array([[.44,.56],[.04,.96]]);qd=np.array([[.8,.2],[.3,.7]])
        rg=np.array([.9,.1]);rd=np.array([.2,.8]);p=np.array([.4,.6])
        np.testing.assert_allclose(rg@qg,p);np.testing.assert_allclose(rd@qd,p)
        self.assertGreater(abs((.5*(rg+rd))@(.5*(qg+qd))-p).max(),.01)

    def test_budget_segment_bounds_and_zero(self):
        H,_,_=project_joint(self.K,self.prior,self.release)
        K=self.rng.random((3,4))+.01;K/=K.sum()
        for ep,er in [(0,0),(.03,.08),(.2,.1)]:
            J,t=budget_segment(H,K,self.prior,self.release,ep,er)
            self.assertLessEqual(abs(J.sum(0)-self.prior).sum(),ep+1e-10)
            self.assertLessEqual(abs(J.sum(1)-self.release).sum(),er+1e-10)
            self.assertGreater(J.min(),0)
            self.assertAlmostEqual(J.sum(),1.)
            if ep==er==0:np.testing.assert_array_equal(J,H)

    def small_problem(self):
        cfg={**CONFIG['signal'],'contexts':2,'target_bins':4,'release_events':3,
             'fit_episodes':80,'tune_episodes':20,'select_episodes':40,'test_episodes':40}
        data=generate_data(9801,cfg,'dependent');ix=indices(cfg)
        return cfg,data,ix

    def test_full_tree_hard_inheritance_and_budget(self):
        cfg,data,ix=self.small_problem();gen,disc,_=fit_models(data,cfg,ix)
        contract=supplied_contract(disc,cfg,True,True)
        for eps in [0.,.05,.2]:
            tree=build_tree(gen,disc,contract,.5,eps,'hard' if eps==0 else 'budget')
            d=tree['diagnostics']
            self.assertLessEqual(d['column_max_l1'],eps+1e-10)
            self.assertLessEqual(d['row_max_l1'],eps+1e-10)
            self.assertLessEqual(d['root_leaf_max_l1'],4*eps+4e-10)

    def test_test_labels_cannot_change_fit_or_selection(self):
        cfg,data,ix=self.small_problem();gen,disc,fit=fit_models(data,cfg,ix)
        contract=supplied_contract(disc,cfg,False,False)
        methods,choice=choose_offline_methods(gen,disc,contract,data,ix,cfg)
        changed=tuple(x.copy() for x in data)
        changed[1][ix['test']]=(changed[1][ix['test']]+1)%cfg['target_bins']
        g2,d2,f2=fit_models(changed,cfg,ix)
        np.testing.assert_array_equal(gen,g2);np.testing.assert_array_equal(disc,d2)
        m2,c2=choose_offline_methods(g2,d2,contract,changed,ix,cfg)
        self.assertEqual(choice,c2)
        for k in methods:np.testing.assert_array_equal(methods[k]['q2'],m2[k]['q2'])

class ClockTests(unittest.TestCase):
    def setUp(self):
        self.cfg={**CONFIG['online'],'fit_episodes':80,'stream_episodes':50,'target_delay':12,
                  'early_post_window':10,'late_post_window':10}
        self.fit,self.stream=generate_stream(771,self.cfg,'both_shift')

    def test_feedback_access_and_duplicate_rejected(self):
        m=ClockModel(self.fit,self.cfg,'two_clock')
        with self.assertRaises(ValueError):m.receive('y',0,11,0,0,0,0)
        m.receive('e1',0,1,0,1)
        with self.assertRaises(ValueError):m.receive('e1',0,2,0,1)
        self.assertEqual(m.target_updates,0);self.assertEqual(m.event_updates,1)

    def test_mature_only_defers_event_model_updates(self):
        m=ClockModel(self.fit,self.cfg,'mature_only');before=m.ce1.copy()
        m.receive('e1',0,1,0,1)
        np.testing.assert_array_equal(before,m.ce1)
        m.receive('y',0,12,0,1,2,3)
        self.assertEqual(m.event_updates,2);self.assertEqual(m.target_updates,1)

    def test_future_target_noninterference(self):
        base,trace,pred=replay(self.fit,self.stream,self.cfg,'two_clock',True)
        altered=tuple(x.copy() for x in self.stream);changed_origin=15
        altered[1][changed_origin]=(altered[1][changed_origin]+1)%self.cfg['target_bins']
        _,other,_=replay(self.fit,altered,self.cfg,'two_clock',True)
        maturity=changed_origin+self.cfg['target_delay']
        self.assertEqual([x for x in trace if x['time']<maturity],[x for x in other if x['time']<maturity])
        self.assertLess(base['maximum_coherence_error'],2e-10)

    def test_full_drain_and_immutable_issued_parent(self):
        score,trace,pred=replay(self.fit,self.stream,self.cfg,'two_clock',True)
        self.assertEqual(score['target_updates'],len(self.stream[0]))
        self.assertEqual(score['event_updates'],2*len(self.stream[0]))
        roots={x['origin']:x for x in trace if x['stage']==1}
        for x in trace:
            if x['stage']==2:
                expected=np.asarray(json.loads(roots[x['origin']]['children']))[self.stream[2][x['origin']]]
                np.testing.assert_array_equal(json.loads(x['prior']),expected)

class ResidualAddendumTests(unittest.TestCase):
    def test_separate_frozen_protocol(self):
        from run_addendum import check_addendum
        self.assertEqual(len(check_addendum()),2)

    def test_frozen_skip_and_residual_have_identical_loss(self):
        from run_addendum import residual_targets
        rng=np.random.default_rng(8091);Z=rng.normal(size=(20,2));mu=rng.normal(size=(20,2));h=rng.normal(size=(20,2))
        residual,scale=residual_targets(Z,mu,np.arange(12))
        residual_loss=np.square(residual-h)
        skip_loss=np.square((Z-(mu+scale*h))/scale)
        np.testing.assert_allclose(residual_loss,skip_loss,atol=2e-14)

if __name__=='__main__':unittest.main(verbosity=2)
