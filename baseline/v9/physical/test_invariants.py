"""Targeted mathematical and information-contract checks, not efficacy tests."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import sys
sys.dont_write_bytecode=True
import unittest
import numpy as np
from scipy.stats import norm,binom
import core


class CertificateTests(unittest.TestCase):
    def setUp(self):
        self.r=np.zeros(12)
        self.d=np.random.default_rng(40).normal(size=(12,4))*.05
        self.w=np.full(12,1/12)

    def plan(self,kind='joint_gaussian',d=None,allocation='uniform'):
        d=self.d if d is None else d
        return core.make_plan(self.r,d,[str(i) for i in range(d.shape[1])],self.w,.04,36,.025,
            allocation,kind,np.random.default_rng(41),65536,1e-4,np.random.default_rng(42))

    def test_covariance_diagonal(self):
        p=self.plan();b=p.base
        expected=np.sum((b.weights**2*.04**2/b.counts)[:,None]*b.directions**2,axis=0)
        np.testing.assert_allclose(np.diag(p.covariance),expected,rtol=1e-14)

    def test_covariance_psd(self):
        self.assertGreaterEqual(np.linalg.eigvalsh(self.plan().covariance).min(),-1e-18)

    def test_tolerance_tail(self):
        k,p=core.tolerance_index(65536,.0249,1e-4)
        self.assertLessEqual(p,1e-4)
        self.assertGreater(binom.sf(k-2,65536,.9751),1e-4)

    def test_total_alpha(self):
        p=self.plan();self.assertAlmostEqual(p.alpha_statistical+p.alpha_numerical,.025,15)

    def test_univariate_exact(self):
        p=self.plan(d=self.d[:,:1]);self.assertEqual(p.critical,norm.ppf(.975))
        self.assertEqual(p.alpha_numerical,0)

    def test_bonferroni_matches_v8(self):
        p=self.plan('bonferroni');y=np.random.default_rng(1).normal(size=12)
        x=core.decide(p,y,1e-5);z=core.old.decide(p.base,y,.04,1e-5)
        for k in ['candidate_lambda','estimate','upper','variance']:
            np.testing.assert_allclose(x[k],z[k],atol=1e-15,rtol=1e-13)

    def test_immutable_arrays(self):
        p=self.plan()
        for a in [p.base.reference,p.base.directions,p.base.weights,p.base.counts,p.covariance]:
            self.assertFalse(a.flags.writeable)

    def test_zero_direction(self):
        p=self.plan(d=np.zeros((12,1)));z=core.decide(p,np.ones(12),1e-5)
        self.assertFalse(z['accepted']);self.assertEqual(z['deployed_lambda'],0)

    def test_rejection_exact_fallback(self):
        p=self.plan();z=core.decide(p,np.zeros(12),1e-5)
        self.assertFalse(z['accepted']);self.assertEqual(z['deployed_lambda'],0)

    def test_audit_cannot_change_plan(self):
        p=self.plan();critical=p.critical;before=p.base.counts.copy()
        core.decide(p,np.ones(12),1e-5);core.decide(p,-np.ones(12),1e-5)
        self.assertEqual(p.critical,critical);np.testing.assert_array_equal(before,p.base.counts)

    def test_uniform_counts(self):
        for m in (12,18,36):
            p=core.make_plan(np.zeros(m),np.ones((m,1)),['a'],np.full(m,1/m),.04,36,.025,
                'uniform','bonferroni',np.random.default_rng(0))
            np.testing.assert_array_equal(p.base.counts,np.full(m,36//m))

    def test_conditional_event_implies_bound(self):
        p=self.plan();truth=self.d[:,0]
        # No noise places all moments at truth, within the simultaneous event.
        z=core.decide(p,truth,1e-5)
        for k,lam in enumerate(z['candidate_lambda']):
            diff=np.mean((lam*self.d[:,k]-truth)**2-truth**2)
            self.assertGreaterEqual(z['upper'][k]+1e-12,diff)

    def test_uniform_variance_identity(self):
        p=self.plan();B=np.sum(self.w[:,None]*self.d**2,axis=0)
        np.testing.assert_allclose(np.diag(p.covariance),.04**2*B/36,rtol=1e-14)

    def test_pair_noise_single_application(self):
        p=self.plan();self.assertAlmostEqual(p.covariance[0,0],.04**2*np.mean(self.d[:,0]**2)/36)

    def test_joint_reproducible(self):
        self.assertEqual(self.plan().critical,self.plan().critical)

    def test_perfect_correlation_critical(self):
        p=self.plan(d=np.repeat(self.d[:,:1],4,axis=1))
        self.assertGreater(p.critical,1.9);self.assertLess(p.critical,2.15)

    def test_no_eigenvalue_clipping(self):
        p=self.plan();A,se=core.standardized_loadings(p.base,.04)
        np.testing.assert_allclose(A.T@A,p.covariance/(se[:,None]*se[None,:]),atol=1e-14)

    def test_joint_proposal_budget(self):
        p=self.plan(allocation='joint_proposal')
        self.assertEqual(p.base.counts.sum(),36);self.assertGreaterEqual(p.base.counts.min(),1)
        self.assertTrue(np.isfinite(p.planning_objective))

    def test_margin_is_not_tuned(self):
        p=self.plan();y=self.d[:,0]*3
        z=core.decide(p,y,1e6);self.assertFalse(z['accepted'])

    def test_bad_audit_shape(self):
        with self.assertRaises(ValueError):core.decide(self.plan(),np.zeros(3),1e-5)

    def test_bad_numerical_budget(self):
        b=core.old.make_plan(self.r,self.d,['0','1','2','3'],self.w,.04,36,.025,'uniform')
        with self.assertRaises(ValueError):core.joint_critical(b,.04,np.random.default_rng(0),65536,.1)


if __name__=='__main__': unittest.main(verbosity=2)
