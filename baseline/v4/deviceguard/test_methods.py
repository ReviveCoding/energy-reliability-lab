from __future__ import annotations
import os
for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_key]='1'
import sys
sys.dont_write_bytecode=True
import copy,json,unittest
from pathlib import Path
import numpy as np
import methods as m
from acquisition_v4 import conditional_query,pick_greedy,acquire
C=json.loads((Path(__file__).parent/'protocol.json').read_text())

class Invariants(unittest.TestCase):
    def setUp(self):
        self.public=m.generate(90001,10,10,'seasonal','public',False,False,C)
        self.test=m.generate(90001,11,8,'seasonal','seasonal',True,True,C)

    def test_train_test_ages_and_split_ids(self):
        self.assertEqual(set(np.unique(self.public.age[1])),{1.,2.,3.})
        self.assertEqual(set(np.unique(self.test.age[1])),{6.,9.,12.})
        self.assertTrue(set(self.public.ids).isdisjoint(self.test.ids))
        self.assertTrue(np.all(self.test.cutoff+C['forecast_lead']==self.test.target_time))

    def test_known_gaussian_covariances_psd_negative_seasonal(self):
        for f in ('ar1','ar2','seasonal'):
            S=m.true_covariance(f,C);self.assertGreater(np.linalg.eigvalsh(S).min(),-1e-10)
        self.assertLess(m.true_covariance('seasonal',C)[0,6],0)

    def test_shared_channel_information_no_family_or_outcome_labels(self):
        altered=copy.deepcopy(self.public);altered.family='not_a_model_family';altered.y[:]=1e8;altered.weather[:]=-1e7
        a,b=m.fit_channels(self.public,C),m.fit_channels(altered,C)
        for name in a:
            for key in a[name]:
                if isinstance(a[name][key],str):self.assertEqual(a[name][key],b[name][key])
                else:np.testing.assert_array_equal(a[name][key],b[name][key])

    def test_predictor_no_hidden_truth_and_positive_uncertainty(self):
        for ch in m.fit_channels(self.public,C).values():
            pred,var=m.moments(self.test.observed,self.test.age,ch)
            changed=copy.deepcopy(self.test);changed.weather[:]=1e9;changed.y[:]=-1e9
            np.testing.assert_array_equal(pred,m.moments(changed.observed,changed.age,ch)[0])
            self.assertTrue(np.isfinite(var).all() and (var>0).all())
            self.assertGreater(np.linalg.eigvalsh(ch['S']).min(),0)

    def test_age_hat_no_extrapolation_explosion(self):
        B=m.hat_basis(np.array([-100,0,1,3,6,12,100]),C['channel']['age_knots'])
        np.testing.assert_allclose(B.sum(axis=1),1)
        self.assertTrue((B>=0).all());np.testing.assert_array_equal(B[0],B[1]);np.testing.assert_array_equal(B[-1],B[-2])

    def test_gaussian_update_matches_direct_two_reading_conditioning(self):
        ch=m.fit_channels(self.public,C)['empirical_covariance'];d=self.test;R=.25
        before,expected,gain,reduction=conditional_query(d.observed,d.age,ch,R)
        si,hh,wi,ti=1,0,0,0;j=ch['lead'];k=int(j+d.age[si,hh,wi,ti]);S=ch['S'];mu=ch['mu']
        matrix=np.array([[S[k,k]+ch['stale_r'],S[k,j]],[S[j,k],S[j,j]+R]])
        cov=np.array([S[0,k],S[0,j]]);obs=np.array([d.observed[si,hh,wi,ti],.43])
        direct=mu+cov@np.linalg.solve(matrix,obs-mu)
        updated=before[si,hh,wi,ti]+gain[si,hh,wi,ti]*(obs[1]-expected[si,hh,wi,ti])
        self.assertAlmostEqual(direct,updated,places=12)
        directv=S[0,0]-cov@np.linalg.solve(matrix,cov)
        oldv=m.moments(d.observed,d.age,ch)[1][si,hh,wi,ti]
        self.assertAlmostEqual(directv,oldv-reduction[si,hh,wi,ti],places=12)

    def test_random_control_preserves_intercept(self):
        B=m.basis(11,'intercept_random1',90001,80,C)
        np.testing.assert_array_equal(B[:,0],np.eye(11)[:,0]);np.testing.assert_allclose(B.T@B,np.eye(2),atol=1e-14)
        self.assertEqual(B[0,1],0.)

    def test_household_statistics_invariant_to_internal_replication(self):
        rng=m.random(90001,21,C);x=rng.normal(size=(3,5,2,4,3));y=rng.normal(size=(5,2,4));weights=np.array([.6,.2,.2])
        a=m.statistics(x,y,weights);b=m.statistics(np.repeat(x,2,axis=3),np.repeat(y,2,axis=2),weights)
        for aa,bb in zip(a,b):np.testing.assert_allclose(aa,bb,atol=1e-12)

    def test_restricted_dp_complement_and_shrink_identities(self):
        rng=m.random(90001,22,C);A=rng.normal(size=(20,11,11));H=np.einsum('hji,hjk->hik',A,A);b=rng.normal(size=(20,11))
        start=rng.normal(size=11);B=m.basis(11,'residual2',90001,0,C);mask,z=m.draws(90001,23,20,11,C,5)
        fit,diag=m.adapt(H,b,start,B,mask,z,C);self.assertLess(diag['frozen_complement_max'],1e-14)
        full=rng.normal(size=11);np.testing.assert_allclose(m.shrink(full,start,B,1),full,atol=1e-14)
        for alpha in C['shrink_alphas']:
            out=m.shrink(full,start,B,alpha);np.testing.assert_allclose(B.T@(out-start),B.T@(full-start),atol=1e-14)

    def test_probe_add_remove_sensitivity_fixed_normalizer(self):
        rng=m.random(90001,24,C);H=np.tile(np.eye(11),(5,1,1));b=rng.normal(size=(5,11))*1e4;start=np.ones(11);B=m.basis(11,'residual2',0,0,C)
        probe=copy.deepcopy(C['probe']);probe['threshold_standard_deviations']=0
        ba,da=m.noisy_probe(H,b,start,B,np.random.default_rng(4),probe,256)
        bb,db=m.noisy_probe(H[:-1],b[:-1],start,B,np.random.default_rng(4),probe,256)
        releaseda=ba[:,-1]*da['probe_noisy_norm'];releasedb=bb[:,-1]*db['probe_noisy_norm']
        self.assertLessEqual(np.linalg.norm(releaseda-releasedb),probe['clip_C']/256+1e-14)
        np.testing.assert_allclose(ba.T@ba,np.eye(3),atol=1e-14)

    def test_probe_composes_with_training_at_same_budget(self):
        p=m.privacy(C);self.assertGreater(p['probe_train_sigma'],2)
        self.assertLessEqual(p['probe_epsilon'],p['epsilon_per_baseline_recipe']+1e-12)
        self.assertGreater(p['epsilon_joint_nine_plus_probe_same_condition'],p['epsilon_joint_nine_baseline_fits_same_condition'])

    def test_query_budget_deadline_placebo_and_no_target_scoring(self):
        ch=m.calibrate(m.fit_channels(self.public,C)['empirical_covariance'],self.public);mean,_=m.moments(self.test.observed,self.test.age,ch)
        x=m.features(self.test,mean);trans=m.standardize(x,self.test.y);weights=np.zeros(x.shape[-1]);weights[5]=1
        rows,events=acquire(90001,2,self.test,ch,weights,trans,C)
        for row in rows:
            self.assertEqual(row['actual_cost'],0 if row['policy']=='none' else row['budget'])
            self.assertEqual(row['late_purchases'],0);self.assertEqual(row['duplicate_case_purchases'],0)
            if row['policy']=='placebo':self.assertEqual(row['mse_change_from_none'],0)
        for ev in events:
            self.assertLess(ev['measurement_time'],ev['target_time']);self.assertLessEqual(ev['arrival_time'],ev['deadline'])
        altered=copy.deepcopy(self.test);altered.y[:]=1e7;altered.weather[:]=-1e9;altered.current[:]=5e6
        other,new_events=acquire(90001,2,altered,ch,weights,trans,C)
        self.assertEqual(events,new_events)
        for a,b in zip(rows,other):self.assertEqual(a['purchases'],b['purchases'])

if __name__=='__main__':unittest.main()
