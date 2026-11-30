import copy,json,unittest
from common import ROOT,old,normalize,linear_fit,linear_predict
import numpy as np
from market import train_pair,fit_gamma
from diagnostic import LinearShared
from offline import joint_components,mix_components,build_tree,reserve_indices,fit_sources,weights_grid
from online import Model,shrink_prior,contrast_basis,generate_stream,replay,tree_hash,coherence
CFG=json.loads((ROOT/'config.json').read_text())

class MarketTests(unittest.TestCase):
    def test_paired_initialization_and_rng(self):
        cfg={**CFG['market'],'synthetic_rows':800,'candidate_steps':4};data=old.synthetic_market(9891,cfg)
        start=old.TinySharedNetwork(data['X'].shape[-1],8,91)
        a=train_pair(start,data,cfg,112,old.ARMS['none']);b=train_pair(start,data,cfg,112,old.ARMS['none'])
        np.testing.assert_array_equal(a.predict(data['X'][0]),b.predict(data['X'][0]))
        self.assertFalse(np.array_equal(start.W,a.W))
    def test_zero_weight_aux_does_not_change_primary_gradient(self):
        rng=np.random.default_rng(43);X=rng.normal(size=(16,4));Y=rng.normal(size=(16,3))
        a=old.TinySharedNetwork(4,3,9);b=a.copy();b.V[:,1:]+=20;b.c[1:]-=11
        a.step(X,Y,np.array([1.,0.,0.]),.01,0);b.step(X,Y,np.array([1.,0.,0.]),.01,0)
        np.testing.assert_array_equal(a.W,b.W);np.testing.assert_array_equal(a.predict(X)[:,0],b.predict(X)[:,0])
    def test_zero_direction_falls_back(self):
        cfg=CFG['market'];B=np.ones((4,100));d=np.zeros_like(B);state=np.zeros_like(B,dtype=int);y=np.zeros(100);ix=np.arange(100)
        for obj in ('mse','Wh_mae'):np.testing.assert_array_equal(fit_gamma(B,d,state,y,ix,cfg,obj),np.zeros(3))
    def test_residual_skip_identity(self):
        rng=np.random.default_rng(4);h,z,m=rng.normal(size=(3,20))
        np.testing.assert_allclose((h-(z-m))**2,((h+m)-z)**2,rtol=1e-13,atol=1e-13)
    def test_linear_aux_features_do_not_expand_ols(self):
        rng=np.random.default_rng(7);X=rng.normal(size=(100,4));Z=X@rng.normal(size=(4,2))+.4;y=rng.normal(size=100)
        base=linear_predict(X,np.linalg.lstsq(np.column_stack((X,np.ones(100))),y,rcond=None)[0])
        aug=np.column_stack((X,Z,np.ones(100)));pred=aug@np.linalg.lstsq(aug,y,rcond=None)[0]
        np.testing.assert_allclose(base,pred,atol=1e-12)
    def test_linear_shared_gradient(self):
        rng=np.random.default_rng(9);X=rng.normal(size=(11,3));Y=rng.normal(size=(11,3));w=np.array([1.,.5,.5]);m=LinearShared(3,2,15)
        _,g=m.gradients(X,Y,w);orig=m.W[1,0];eps=1e-6;m.W[1,0]=orig+eps;hi=m.gradients(X,Y,w)[0];m.W[1,0]=orig-eps;lo=m.gradients(X,Y,w)[0]
        self.assertAlmostEqual(g['W'][1,0],(hi-lo)/(2*eps),places=7)

class OfflineTests(unittest.TestCase):
    def sample(self):
        rng=np.random.default_rng(41);G=normalize(rng.uniform(.1,1,(2,3,3,4)).reshape(2,-1)).reshape(2,3,3,4)
        D=normalize(rng.uniform(.1,1,(2,3,3,4)).reshape(2,-1)).reshape(2,3,3,4)
        cfg={**CFG['offline'],'contexts':2};p=normalize(rng.uniform(.1,1,(2,4)));r1=normalize(rng.uniform(.1,1,(2,3)));r2=normalize(rng.uniform(.1,1,(2,3,3)))
        return G,D,dict(p0=p,rho1=r1,rho2=r2),cfg
    def test_all_grid_marginals(self):
        G,D,C,cfg=self.sample()
        for w in weights_grid():
            _,d=build_tree(G,D,C,w,cfg);self.assertLess(d['max_coherence_error'],1e-8);self.assertLess(d['root_leaf_error'],1e-8)
    def test_independence_exact_no_response(self):
        G,D,C,cfg=self.sample();tree,diag=build_tree(G,D,C,np.array([1.,0.,0.]),cfg)
        self.assertLess(diag['max_event_response_tv'],1e-14)
        np.testing.assert_allclose(tree['q2'],np.broadcast_to(C['p0'][:,None,None,:],tree['q2'].shape),atol=1e-15)
    def test_event_gate_counterexample(self):
        G=np.array([[.4,.1],[.1,.4]]);D=np.array([[.1,.4],[.4,.1]]);delta=D-G;lam=np.array([1.,0.]);J=G+lam[:,None]*delta
        np.testing.assert_allclose(J.sum(0),[.2,.8]);self.assertGreater(np.linalg.norm(delta.T@lam),.1)
    def test_history_gating_keeps_joint_contract(self):
        G,D,C,cfg=self.sample();rng=np.random.default_rng(2);data=(rng.integers(2,size=50),rng.integers(4,size=50),rng.integers(3,size=50),rng.integers(3,size=50))
        tree,d=build_tree(G,D,C,np.array([.25,.5,.25]),cfg,data);before=[x.copy() for x in (tree['p0'],tree['q1'],tree['q2'])]
        _=tree['q2'][1,2,1];self.assertLess(d['max_coherence_error'],1e-8)
        for a,b in zip(before,(tree['p0'],tree['q1'],tree['q2'])):np.testing.assert_array_equal(a,b)
    def test_reserve_disjoint_and_label_cost(self):
        cfg=CFG['offline'];ix=reserve_indices(cfg);self.assertFalse(set(ix['fit'])&set(ix['contract']))
        self.assertEqual(len(ix['fit'])+len(ix['contract']),cfg['fit_episodes'])
    def test_invalid_mix_rejected(self):
        with self.assertRaises(ValueError):mix_components(np.ones((3,2,2)),[.8,.8,0])

class OnlineTests(unittest.TestCase):
    def setup(self):
        cfg={**CFG['online'],'fit_episodes':100,'stream_episodes':64};fit,stream=generate_stream(818,cfg,'stable');return cfg,fit,stream
    def test_single_event_prior_nonidentifiability(self):
        rng=np.random.default_rng(3);A=rng.uniform(.1,1,(3,4));A/=A.sum(0);_,_,vt=np.linalg.svd(A,full_matrices=True);v=vt[-1]
        self.assertLess(np.linalg.norm(A@v),1e-12);self.assertAlmostEqual(v.sum(),0,places=12)
    def test_spectral_null_operator_zero_update(self):
        cfg=CFG['online'];A=np.full((9,4),1/9);p=np.array([.1,.2,.3,.4]);new,diag=shrink_prior(p,A,np.arange(9),cfg,True)
        np.testing.assert_allclose(new,p,atol=1e-15);self.assertEqual(diag['retained_directions'],0)
    def test_inverse_simplex_and_cap(self):
        rng=np.random.default_rng(3);A=rng.uniform(.01,1,(9,4));A/=A.sum(0);p=normalize(rng.uniform(.01,1,4));counts=rng.integers(0,100,9)
        for spectral in (True,False):
            new,d=shrink_prior(p,A,counts,CFG['online'],spectral);self.assertTrue(np.all(new>=0));self.assertAlmostEqual(new.sum(),1);self.assertLessEqual(abs(new-p).sum(),.2+1e-12)
    def test_early_target_rejected(self):
        cfg,fit,_=self.setup();m=Model(fit,cfg,'spectral_joint')
        with self.assertRaises(ValueError):m.receive('y',10,11,0,0,0,1)
        with self.assertRaises(ValueError):m.receive('e1',10,11,0,e1=0,y=1)
    def test_duplicate_receipt_rejected(self):
        cfg,fit,_=self.setup();m=Model(fit,cfg,'mature_only');m.receive('e1',0,1,0,e1=0)
        with self.assertRaises(ValueError):m.receive('e1',0,1,0,e1=0)
    def test_issued_tree_immutable(self):
        cfg,fit,_=self.setup();m=Model(fit,cfg,'spectral_joint');tree,_=m.issue(0,0);h=tree_hash(tree)
        m.receive('e1',0,1,0,e1=1);m.receive('e2',0,4,0,e1=1,e2=2);m.receive('y',0,24,0,e1=1,e2=2,y=3)
        self.assertEqual(h,tree_hash(tree));self.assertLess(coherence(tree),1e-9)
    def test_cohort_alignment_equivalent_to_mature(self):
        cfg,fit,stream=self.setup();a=replay(fit,stream,cfg,'mature_only')[3];b=replay(fit,stream,cfg,'cohort_aligned')[3]
        np.testing.assert_array_equal(a,b)
    def test_counterfactual_worlds_identical_before_maturity(self):
        cfg,_,_=self.setup();fa,a=generate_stream(818,cfg,'indistinguishable_prior');fb,b=generate_stream(818,cfg,'indistinguishable_law');shift=32
        np.testing.assert_array_equal(a[2],b[2]);np.testing.assert_array_equal(a[3],b[3])
        ha=replay(fa,a,cfg,'spectral_joint')[2];hb=replay(fb,b,cfg,'spectral_joint')[2]
        self.assertEqual(ha[shift:shift+24],hb[shift:shift+24])

if __name__=='__main__':unittest.main()
