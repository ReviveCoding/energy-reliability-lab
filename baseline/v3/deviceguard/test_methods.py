import copy
import json
from pathlib import Path
import unittest
import numpy as np
import methods as m

C=json.loads((Path(__file__).parent/'protocol.json').read_text())


class ScientificContracts(unittest.TestCase):
    def test_loading_inverse_gain_can_exceed_one(self):
        channel={'variance':1.,'mu':0.,'a':.2,'stale_r':.001,'normal_r':.1,'offset':0.,'family':'corruption'}
        observed=np.ones((3,2,1,3));mean,var=m.moments(observed,np.zeros_like(observed),channel)
        self.assertGreater(float(mean[1,0,0,0]),1.)
        self.assertTrue(np.all(var>=0))

    def test_lag_posterior_age_and_no_information_limits(self):
        ch=m.oracle_channel('lag','lag_seen_age',C);obs=np.ones((3,1,1,4));age=np.zeros_like(obs)
        age[1,0,0]=[0,1,6,12]
        mean,var=m.moments(obs,age,ch)
        self.assertTrue(np.all(np.diff(mean[1,0,0])<0))
        self.assertTrue(np.all(np.diff(var[1,0,0])>0))
        np.testing.assert_array_equal(mean[2],np.zeros((1,1,4)))
        np.testing.assert_array_equal(var[2],np.ones((1,1,4)))

    def test_lag_is_actual_history_observation(self):
        cfg=copy.deepcopy(C);cfg['weather']['lag_noise_sd']=0.
        d=m.generate(991,12,6,'lag','lag_unseen_age',False,cfg)
        expected=np.take_along_axis(d.history,cfg['maximum_lag']+np.arange(cfg['horizon'])[None,None,:]-d.age[1].astype(int),axis=-1)
        np.testing.assert_array_equal(d.observed[1],expected)
        self.assertGreater(np.max(abs(d.observed[1]-d.weather)),.1)

    def test_learned_features_do_not_read_hidden_weather_or_outcomes(self):
        p=m.generate(993,10,8,'lag','public',False,C);ch=m.fit_channel(p,C)
        d=m.generate(993,11,8,'lag','lag_unseen_age',True,C)
        a=m.features(d,'posterior',ch);changed=copy.deepcopy(d)
        changed.weather+=1e6;changed.history-=1e6;changed.y*=1e6
        np.testing.assert_array_equal(a,m.features(changed,'posterior',ch))

    def test_restricted_adaptation_preserves_frozen_complement(self):
        rng=np.random.default_rng(17);g=np.tile(np.eye(5),(3,1,1));b=rng.normal(size=(3,5));start=rng.normal(size=5)
        cfg=copy.deepcopy(C);cfg['private_mechanism']['steps']=4
        B=np.eye(5)[:,[0,2]];masks=np.ones((4,3),bool);noise=rng.normal(size=(4,5))
        out,_=m.adapt(g,b,start,B,masks,noise,cfg)
        np.testing.assert_array_equal(out[[1,3,4]],start[[1,3,4]])
        self.assertGreater(np.linalg.norm(out-start),0)

    def test_random_control_same_dimension_orthonormal(self):
        B=m.basis(11,'dp_random2',101,C)
        self.assertEqual(B.shape,(11,2));np.testing.assert_allclose(B.T@B,np.eye(2),atol=1e-14)

    def test_whole_household_one_step_add_remove_sensitivity(self):
        cfg=copy.deepcopy(C);pc=cfg['private_mechanism'];pc['steps']=1
        H=np.eye(3)[None,...];b=np.array([[100.,-20.,5.]])
        base=np.zeros(3);B=np.eye(3);z=np.array([[.4,-1.,2.]])
        a,_=m.adapt(H,b,base,B,np.ones((1,1),bool),z,cfg)
        r,_=m.adapt(H,b,base,B,np.zeros((1,1),bool),z,cfg)
        sensitivity=np.linalg.norm(a-r)*pc['fixed_public_normalizer']/pc['learning_rate']
        self.assertLessEqual(sensitivity,pc['clip_C']+1e-12)
        self.assertGreater(np.linalg.norm(r),0)

    def test_full_update_matches_frozen_v2_identity_mechanism(self):
        rng=np.random.default_rng(25);n,p=7,5;a=rng.normal(size=(n,p,p));H=a.transpose(0,2,1)@a
        b=rng.normal(size=(n,p));start=rng.normal(size=p);masks=rng.random((6,n))<.4;z=rng.normal(size=(6,p))
        actual,_=m.adapt(H,b,start,np.eye(p),masks,z,C)
        expected,_=m.ref.train(H,b,start,np.ones(p),masks,z,C)
        np.testing.assert_allclose(actual,expected,atol=1e-14)

    def test_variance_voi_same_order_and_placebo_no_change(self):
        d=m.generate(997,10,4,'lag','lag_unseen_age',True,C);ch=m.oracle_channel('lag','lag_unseen_age',C)
        x=m.features(d,'posterior',ch);t=m.standardize(x,d.y);w=np.linspace(-.2,.5,11)
        rows=m.acquire(997,d,ch,ch,w,t,C);by={r['policy']:r for r in rows}
        self.assertTrue(by['voi']['same_selection_as_variance'])
        self.assertEqual(by['placebo']['mse_change_from_none'],0.)
        self.assertEqual(len({r['purchases'] for r in rows if r['policy']!='none'}),1)

    def test_fresh_public_channel_estimator_reasonable_and_privacy_unchanged(self):
        d=m.generate(999,10,128,'lag','public',False,C);ch=m.fit_channel(d,C)
        self.assertLess(abs(ch['rho']-.88),.03);self.assertLess(abs(ch['stale_r']-.04),.005)
        pc=C['private_mechanism'];privacy=m.ref.privacy_bound(pc['poisson_probability'],pc['noise_multiplier'],pc['steps'],pc['delta'])
        self.assertAlmostEqual(privacy['epsilon'],5.2247819588,places=9)


if __name__=='__main__':unittest.main(verbosity=2)
