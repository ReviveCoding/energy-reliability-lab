from __future__ import annotations
import json,unittest
from pathlib import Path
import numpy as np
from unittest.mock import patch
from methods import (generate,public_model,transformed,fit_dp,sensitivity,features,transform,
    choose,private_grid_select,privacy,bounded_losses,conditional_query,v4,group_index,query_data,calibrate_utility)


class Invariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=json.loads((Path(__file__).parent/'protocol.json').read_text())
        cls.ch,cls.trans,cls.start,cls.public,cls.ids=public_model(96101,7000,'seasonal',cls.c,.65)

    def test_private_budget_parallel_same_epsilon(self):
        p=privacy(self.c)
        self.assertLessEqual(p['gaussian_validation_epsilon'],p['epsilon_per_train_recipe']+1e-10)
        self.assertAlmostEqual(p['split_pipeline_parallel_epsilon'],p['epsilon_per_train_recipe'])

    def test_bounded_household_contribution_and_adjacency(self):
        p=np.full((3,2,1,2),100.);y=np.zeros((2,1,2));z=bounded_losses(p,y,2.)
        np.testing.assert_array_equal(z,[2.,2.])
        # A household's four contrast coordinates are each in [-cap,cap].
        self.assertLessEqual(np.linalg.norm(np.array([2.,-2.,2.,-2.]))/128,2*np.sqrt(4)/128)

    def test_private_selector_sampling_radius_not_just_noise(self):
        p=privacy(self.c);cfg=self.c['private_selection'];arr=np.ones((5,128));arr[0]=0.
        choices,diag=private_grid_select(arr,cfg,p,np.random.default_rng(3),np.random.default_rng(5))
        self.assertGreater(diag[0]['sampling_radius'],0)
        self.assertGreater(diag[0]['dp_noise_radius'],0)
        self.assertEqual(choices['private_gaussian_certified'],0)

    def test_selector_neutral_falls_back(self):
        p=privacy(self.c);arr=np.ones((5,128))
        choices,_=private_grid_select(arr,self.c['private_selection'],p,np.random.default_rng(7),np.random.default_rng(8))
        self.assertEqual(choices['private_gaussian_certified'],4)

    def test_noquery_for_negative_or_price_dominated_scores(self):
        s=np.array([[-1.,-2.,0.],[.2,.1,.3]])
        chosen=choose(s,[1,3],np.ones_like(s,bool),3,np.arange(3),True,.1)
        np.testing.assert_array_equal(chosen,[-1,-1,-1])

    def test_forced_cost_equal_and_optional_upper_bound(self):
        s=np.array([[.2,.1,.3,.8],[.9,.2,.5,.1]])
        e=np.array([[True]*4,[True,False,True,True]])
        for optional in [True,False]:
            chosen=choose(s,[1,3],e,2,np.arange(4),optional,.5)
            ix=np.flatnonzero(chosen>=0);cost=np.array([1,3])[chosen[ix]].sum()
            self.assertLessEqual(cost,2)
            if not optional:self.assertEqual(cost,2)
            self.assertTrue(np.all(e[chosen[ix],ix]))

    def test_fitted_sensitivity_matches_finite_difference(self):
        m,_=v4.moments(self.public.observed,self.public.age,self.ch)
        w=self.start+np.random.default_rng(11).normal(0,.02,len(self.start))
        x,_=transform(features(self.public,m),self.public.y,self.trans)
        x1,_=transform(features(self.public,m+1e-5),self.public.y,self.trans)
        actual=np.einsum('shwtd,d->shwt',x1-x,w)/1e-5
        np.testing.assert_allclose(actual,sensitivity(self.public,w,self.trans),rtol=1e-8,atol=1e-9)

    def test_exact_homogeneous_sensitivity_has_no_calendar_rank(self):
        w=np.zeros_like(self.start);w[5]=1
        d=sensitivity(self.public,w,self.trans)
        self.assertEqual(float(d.max()-d.min()),0.)
        m,_=v4.moments(self.public.observed,self.public.age,self.ch)
        self.assertEqual(d.shape,m.shape)

    def test_restricted_fit_keeps_orthogonal_coordinates(self):
        x,y=transformed(self.public,self.ch,self.trans)
        w,d=fit_dp(96101,4321,x,y,self.start,'residual2',[1/3]*3,self.c,128)
        mask=np.ones(len(w),bool);mask[[0,5]]=False
        np.testing.assert_array_equal(w[mask],self.start[mask])
        self.assertLess(d['frozen_complement_max'],1e-12)

    def test_shrink_all_is_full_and_zero_preserves_subspace(self):
        full=self.start+np.arange(len(self.start))*.01;B=np.eye(len(full))[:,[0,5]]
        np.testing.assert_allclose(v4.shrink(full,self.start,B,1.),full,atol=1e-15)
        zero=v4.shrink(full,self.start,B,0.)
        np.testing.assert_array_equal(zero[[0,5]],full[[0,5]])

    def test_deadline_and_group_metadata(self):
        qd=query_data(96101,5555,self.public,self.ch,self.c)
        self.assertTrue(np.all(qd['eligible'][0]))
        self.assertTrue(np.any(~qd['eligible'][1]))
        self.assertTrue(np.all(qd['cutoff']<qd['target']))
        self.assertEqual(set(np.unique(group_index(self.public))),set(range(20)))

    def test_public_calibration_has_household_units(self):
        qd=query_data(96101,6666,self.public,self.ch,self.c)
        mu,lo,diag=calibrate_utility(self.public,self.ch,self.start,self.trans,qd)
        self.assertEqual(mu.shape,(2,20));self.assertTrue(np.all(lo<=mu))
        self.assertTrue(all(d['households']<=128 for d in diag))
        self.assertTrue(all(d['calibration_cases']>=d['households'] for d in diag))

    def test_private_selection_fixed_denominator_under_add_remove(self):
        p=privacy(self.c);cfg=self.c['private_selection']
        data=np.ones((5,128));data[0,0]=0.
        _,a=private_grid_select(data,cfg,p,np.random.default_rng(4),np.random.default_rng(5))
        _,b=private_grid_select(data[:,1:],cfg,p,np.random.default_rng(4),np.random.default_rng(5))
        self.assertAlmostEqual(a[0]['nonprivate_validation_contrast']-b[0]['nonprivate_validation_contrast'],-1/128)
        self.assertEqual(a[0]['gaussian_sd'],b[0]['gaussian_sd'])

    def test_training_normalizer_fixed_after_household_removal(self):
        x,y=transformed(self.public,self.ch,self.trans)
        seen=[]
        def capture(H,b,start,B,masks,noise,config):
            seen.append(config['private_mechanism']['fixed_public_normalizer'])
            return start,{}
        with patch.object(v4,'adapt',side_effect=capture):
            fit_dp(96101,88,x,y,self.start,'full',[1/3]*3,self.c,128)
            fit_dp(96101,88,x[:,1:],y[1:],self.start,'full',[1/3]*3,self.c,128)
        self.assertEqual(seen,[16.,16.])


if __name__=='__main__':unittest.main()
