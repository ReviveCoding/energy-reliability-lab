import json,unittest
import numpy as np
from common import ROOT,normalize
from market import choose_direction,oof_splits,fit_gamma
from offline import old4,offline3,history_final,mix_trees,diagnose,joint_from_tree
from online import JointSet,robust_gate,binomial_interval,confidence_bounds,generate_stream,replay,Model,tree_hash,true_joint
CFG=json.loads((ROOT/'config.json').read_text())

class MarketTests(unittest.TestCase):
    def test_shrink_profile_recovers_large_good_direction(self):
        n=300;B=np.zeros((4,n));ds=[np.full_like(B,10.),np.full_like(B,.5)];s=np.zeros_like(B,int);y=np.ones(n);base=np.arange(40);ix=np.arange(50,250)
        full,_=choose_direction(B,ds,s,y,ix,base,CFG['market'],'mse','full_step_oof')
        profile,_=choose_direction(B,ds,s,y,ix,base,CFG['market'],'mse','shrink_profile_oof')
        self.assertEqual(full,1);self.assertEqual(profile,0)
        self.assertAlmostEqual(fit_gamma(B,ds[0],s,y,np.arange(260,300),CFG['market'],'mse')[0],.1)
    def test_future_gate_and_test_labels_not_read(self):
        rng=np.random.default_rng(31);B=rng.normal(size=(4,200));ds=[rng.normal(size=B.shape) for _ in range(3)];s=np.zeros_like(B,int);y=rng.normal(size=200)
        for rule in ('full_step_all','full_step_oof','normalized_oof','shrink_profile_oof'):
            a=choose_direction(B,ds,s,y,np.arange(40,150),np.arange(30),CFG['market'],'mse',rule);changed=y.copy();changed[150:]+=1e9
            b=choose_direction(B,ds,s,changed,np.arange(40,150),np.arange(30),CFG['market'],'mse',rule)
            self.assertEqual(a,b)
    def test_oof_horizon_purge(self):
        for fit,val in oof_splits(np.arange(200),CFG['market']):self.assertLess(fit[-1]+5,val[0])
    def test_zero_direction_no_nan(self):
        B=np.zeros((4,200));s=np.zeros_like(B,int)
        for obj in ('mse','Wh_mae'):
            j,d=choose_direction(B,[B.copy()],s,np.ones(200),np.arange(30,150),np.arange(25),CFG['market'],obj,'shrink_profile_oof')
            self.assertEqual(j,0);self.assertTrue(np.isfinite(d['scores'][0]))

class OfflineTests(unittest.TestCase):
    def setup(self):
        rng=np.random.default_rng(5);G=normalize(rng.uniform(.1,1,(2,36))).reshape(2,3,3,4);D=normalize(rng.uniform(.1,1,(2,36))).reshape(2,3,3,4)
        C=dict(p0=normalize(rng.uniform(.2,1,(2,4))),rho1=normalize(rng.uniform(.2,1,(2,3))),rho2=normalize(rng.uniform(.2,1,(2,3,3))))
        cfg={**CFG['offline'],'contexts':2};data=(rng.integers(2,size=100),rng.integers(4,size=100),rng.integers(3,size=100),rng.integers(3,size=100))
        return G,D,C,cfg,data
    def test_whole_tree_mixture_common_contract(self):
        G,D,C,cfg,data=self.setup();trees=[old4.build_tree(G,D,C,w,cfg)[0] for w in [np.array([1,0,0]),np.array([0,1,0]),np.array([0,0,1])]]
        mixed=mix_trees(trees,[.2,.3,.5]);diag=diagnose(mixed);self.assertLess(diag['max_coherence_error'],1e-9);self.assertLess(diag['root_leaf_error'],1e-9)
        for k in C:np.testing.assert_allclose(mixed[k],C[k],atol=1e-9)
        np.testing.assert_allclose(joint_from_tree(mixed),sum(w*joint_from_tree(t) for w,t in zip([.2,.3,.5],trees)),atol=1e-12)
    def test_mismatched_contract_rejected(self):
        G,D,C,cfg,data=self.setup();a=old4.build_tree(G,D,C,np.array([1,0,0]),cfg)[0];b={k:v.copy() for k,v in a.items()};b['p0'][0]=b['p0'][0,::-1]
        with self.assertRaises(ValueError):mix_trees([a,b],[.5,.5])
    def test_final_objective_no_worse_on_its_construction_objective(self):
        G,D,C,cfg,data=self.setup();center=np.array([.25,.5,.25]);stage,_=old4.build_tree(G,D,C,center,cfg,data);final,diag=history_final(G,D,C,center,cfg,data)
        counts=np.zeros_like(G);np.add.at(counts,(data[0],data[2],data[3],data[1]),1);stage_value=0.
        for g in range(2):
            parts,_=old4.joint_components(G[g].sum(1),D[g].sum(1),C['p0'][g],C['rho1'][g],cfg['projection_tolerance']);ref=old4.mix_components(parts,center);J=C['rho1'][g,:,None]*stage['q1'][g]
            stage_value+=cfg['history_prior_count']*float(np.sum(ref*np.log(ref/J)))
            for e in range(3):
                parts,_=old4.joint_components(G[g,e],D[g,e],stage['q1'][g,e],C['rho2'][g,e],cfg['projection_tolerance']);ref=old4.mix_components(parts,center);J=C['rho2'][g,e,:,None]*stage['q2'][g,e]
                stage_value+=-float(np.sum(counts[g,e]*np.log(stage['q2'][g,e])))+cfg['history_prior_count']*float(np.sum(ref*np.log(ref/J)))
        self.assertLessEqual(sum(x['objective'] for x in diag['choices']),stage_value+1e-9);self.assertLess(diagnose(final)['max_coherence_error'],1e-9)

class JointSetTests(unittest.TestCase):
    def test_exact_identified_operator(self):
        A=np.array([[.9,.1],[.1,.9]]);p=np.array([.7,.3]);r=A@p;region=JointSet(A,A,r,r);self.assertFalse(region.empty)
        np.testing.assert_allclose(region.prior_intervals(),np.column_stack((p,p)),atol=1e-9)
    def test_nonidentifiability_preserved_and_abstains(self):
        A=np.full((2,2),.5);region=JointSet(A,A,np.array([.5,.5]),np.array([.5,.5]));np.testing.assert_allclose(region.prior_intervals(),[[0,1],[0,1]],atol=1e-9)
        q0=A*np.array([.2,.8])[None];q1=A*np.array([.8,.2])[None];a,d=robust_gate(q0,q1,region,[0,.5,1],1e-8);self.assertEqual(a,0);self.assertEqual(d['status'],'baseline_feasible')
    def test_empty_set_not_silently_replaced(self):
        region=JointSet(np.zeros((2,2)),np.ones((2,2)),[.8,.8],[1,1]);self.assertTrue(region.empty);self.assertIsNone(region.prior_intervals())
        a,d=robust_gate(np.ones((2,2))/4,np.ones((2,2))/4,region,[0,1],1e-8);self.assertEqual(a,0);self.assertEqual(d['status'],'empty_set')
    def test_robust_gain_when_truth_identified(self):
        A=np.array([[.8,.2],[.2,.8]]);p=np.array([.8,.2]);r=A@p;region=JointSet(A,A,r,r);Q0=A*np.array([.2,.8])[None];Q1=A*p[None]
        a,d=robust_gate(Q0,Q1,region,[0,.5,1],1e-8);self.assertGreater(a,0);self.assertLess(d['upper'],0)
    def test_cp_boundaries_and_no_observations(self):
        self.assertEqual(binomial_interval(0,0,.05),(0.,1.));self.assertEqual(binomial_interval(0,5,.05)[0],0.);self.assertEqual(binomial_interval(5,5,.05)[1],1.)
    def test_truth_not_in_prediction_api(self):
        cfg={**CFG['online'],'fit_episodes':100,'stream_episodes':32};fit,stream=generate_stream(971031,cfg,'stable');model=Model(fit,cfg,'joint_set_stable');tree,diag,region=model.issue(0,0)
        self.assertTrue(diag['checked']);self.assertGreater(diag['mean_prior_width'],.9);before=tree_hash(tree)
        model.receive('e1',0,1,0,e1=1);model.receive('e2',0,4,0,e1=1,e2=2);model.receive('y',0,24,0,e1=1,e2=2,y=3);self.assertEqual(before,tree_hash(tree))
    def test_indistinguishable_world_timing(self):
        cfg={**CFG['online'],'fit_episodes':100,'stream_episodes':48};fa,a=generate_stream(971032,cfg,'indistinguishable_prior');fb,b=generate_stream(971032,cfg,'indistinguishable_law')
        ha=replay(fa,a,cfg,'joint_set_stable','indistinguishable_prior',False)[2];hb=replay(fb,b,cfg,'joint_set_stable','indistinguishable_law',False)[2]
        self.assertEqual(ha[24:48],hb[24:48])

if __name__=='__main__':unittest.main()
