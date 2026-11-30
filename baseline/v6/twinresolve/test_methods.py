from __future__ import annotations
import json,unittest
from pathlib import Path
import numpy as np
from methods import v5,v4,IssuedMixture,run_stream
from tails import geometry_matrix,make_features,probabilities,objective,TailCalibrator,frozen_record


def config():
    c=json.loads((Path(__file__).parent/'protocol.json').read_text())
    c.update(mixture_etas=[1.],tail_refit_period=32,tail_minimum=12,tail_maxiter=25)
    return c


class TestTailGeometry(unittest.TestCase):
    def setUp(self):
        self.issue=IssuedMixture.freeze(0,[[-1.,1.],[-.2,2.],[-2.,1.5]],[.2,.3,.5],.2)

    def test_exact_centered_gradient_error(self):
        for y in [-3.,self.issue.lower,.2,self.issue.upper,4.]:
            q=np.array([.21,.17]);z=np.array([y<self.issue.lower,y>self.issue.upper],float)
            e=v5.gradient_from_tails(self.issue,q)-v5.mixture_gradient(self.issue,y)
            scale=2.3;m=geometry_matrix(self.issue,scale)
            self.assertAlmostEqual(float((q-z)@m@(q-z)),float(np.mean((e-e.mean())**2)/scale**2),places=12)

    def test_geometry_translation_invariant(self):
        a=IssuedMixture.freeze(0,self.issue.experts+18.,self.issue.weights,.2)
        np.testing.assert_allclose(geometry_matrix(a,2.),geometry_matrix(self.issue,2.),atol=1e-12)

    def test_identical_experts_have_zero_geometry(self):
        i=IssuedMixture.freeze(0,[[-1.,2.]]*3,[.2,.3,.5],.2)
        np.testing.assert_array_equal(geometry_matrix(i,1.),np.zeros((2,2)))

    def test_softmax_gradient_matches_finite_difference_with_masks(self):
        rng=np.random.default_rng(22);n=9;x=rng.normal(size=(n,7));base=rng.normal(size=(n,3))
        mask=np.ones((n,3),bool);mask[0,0]=False;z=np.eye(3)[rng.integers(0,3,n)][:,[0,2]]
        z[0]=[0.,1.];a=rng.normal(size=(n,2,2));mat=np.einsum('nki,nkj->nij',a,a)+.1*np.eye(2)
        flat=rng.normal(size=14)*.1;_,g=objective(flat,x,base,mask,z,mat,.02)
        eps=1e-6;num=[]
        for i in range(len(flat)):
            d=np.zeros_like(flat);d[i]=eps
            num.append((objective(flat+d,x,base,mask,z,mat,.02)[0]-objective(flat-d,x,base,mask,z,mat,.02)[0])/(2*eps))
        np.testing.assert_allclose(g,num,atol=2e-9,rtol=2e-7)

    def test_zero_logits_recover_reference_and_coherence(self):
        _,q=v5.expected_mixture_gradient(self.issue,.2,.7)
        f=make_features(self.issue,q,.2,.7,None);p=probabilities(np.zeros((7,2)),*f)
        np.testing.assert_allclose(p[[0,2]],q,atol=3e-9)
        self.assertAlmostEqual(float(p.sum()),1.);self.assertGreaterEqual(float(p.min()),0.)

    def test_known_impossible_tail_remains_zero(self):
        i=IssuedMixture.freeze(0,[[0.,1.],[0.,2.]],[.5,.5],.2)
        _,q=v5.expected_mixture_gradient(i,-1.,.5,0.);f=make_features(i,q,-1.,.5,0.)
        theta=np.ones((7,2))*10;p=probabilities(theta,*f)
        self.assertEqual(p[0],0.);self.assertAlmostEqual(float(p.sum()),1.)

    def test_rank_zero_fallback_and_training_objective_nonincrease(self):
        c=config();rng=np.random.default_rng(44)
        for kind in ['brier','geometry']:
            learner=TailCalibrator(kind,c)
            issue=IssuedMixture.freeze(0,[[-1.,1.]]*3,[.2,.3,.5],.2)
            _,q=v5.expected_mixture_gradient(issue,0.,1.)
            record=frozen_record(issue,make_features(issue,q,0.,1.,None),1.)
            for y in rng.normal(.7,1.,50):learner.append(record,float(y),1,1)
            learner.fit(32);row=learner.fit_log[-1]
            self.assertTrue(row['accepted']);self.assertLessEqual(row['end_loss'],row['start_loss']+1e-12)
            if kind=='geometry':self.assertEqual(learner.geometry_fallbacks,1)

    def test_unmatured_append_rejected(self):
        learner=TailCalibrator('brier',config());_,q=v5.expected_mixture_gradient(self.issue,0.,1.)
        record=frozen_record(self.issue,make_features(self.issue,q,0.,1.,None),1.)
        with self.assertRaises(ValueError):learner.append(record,0.,24,23)

    def test_frozen_features_copy_original(self):
        _,q=v5.expected_mixture_gradient(self.issue,0.,1.);features=make_features(self.issue,q,0.,1.,None)
        record=frozen_record(self.issue,features,1.);features[0][:]=99
        self.assertNotEqual(record[0][0],99)


class TestStream(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=config();rng=np.random.default_rng(411)
        cls.cal=rng.normal(size=100);cls.y=rng.normal(size=90)
        cls.cr,cls.rel=v4.make_releases(cls.cal,cls.y,433,cls.cfg,'independent')
        cls.result=run_stream(cls.cal,cls.cr,cls.y,cls.rel,cls.cfg)

    def test_v5_reference_and_experts_exact(self):
        old=v5.run_stream(self.cal,self.cr,self.y,self.rel,self.cfg)[-1];new=self.result[-1]
        mapping={e:e for e in self.cfg['experts']};mapping['mix_uniform']='mix_uniform'
        mapping.update(score_joint_eta1p0='score_joint_eta1p0',gradient_matured_eta1p0='gradient_matured_eta1p0',
                       gradient_gaussian_eta1p0='gradient_joint_eta1p0')
        for a,b in mapping.items():np.testing.assert_allclose(new[a],old[b],atol=1e-13,rtol=0)

    def test_future_targets_do_not_change_issued_decisions(self):
        y=self.y.copy();y[35:]+=12
        changed=run_stream(self.cal,self.cr,y,self.rel,self.cfg)[-1]
        for name,a in self.result[-1].items():np.testing.assert_array_equal(a[:59],changed[name][:59])

    def test_unarrived_second_release_cannot_change_output(self):
        rel=self.rel.copy();rel[35:,1]+=12
        changed=run_stream(self.cal,self.cr,self.y,rel,self.cfg)[-1]
        for name,a in self.result[-1].items():np.testing.assert_array_equal(a[:43],changed[name][:43])

    def test_same_reference_training_rows_and_geometry_diagnostics(self):
        rows={r['method']:r for r in self.result[0]}
        a,b=rows['gradient_brier_eta1p0'],rows['gradient_geometry_eta1p0']
        self.assertEqual(a['tail_training_rows'],b['tail_training_rows'])
        self.assertEqual(a['tail_fit_calls'],b['tail_fit_calls']);self.assertGreater(a['tail_training_rows'],0)
        for stage in range(3):
            r=[r for r in self.result[2] if r['stage']==stage]
            self.assertEqual(len(r),3);self.assertEqual(len({x['n_records'] for x in r}),1)

    def test_issued_ledger_and_jensen_contracts(self):
        for r in self.result[0]:
            for key in ['ledger_error','drained_ledger_error','policy_ledger_error','issued_interval_error','jensen_violation']:
                self.assertLess(r[key],1e-8)

    def test_supported_stream_preserves_physical_output(self):
        c=config();rng=np.random.default_rng(51);cal=rng.gamma(2,.4,100);y=rng.gamma(2,.4,70)
        cr,r=v4.make_releases(cal,y,52,c,'independent');out=run_stream(cal,cr,y,r,c,centers=np.zeros(len(y)))
        for row in out[0]:self.assertEqual(row['support_violation_rate'],0.)


if __name__=='__main__':unittest.main()
