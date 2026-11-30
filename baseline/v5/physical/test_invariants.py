"""Independent arithmetic, physical-contract, and information-flow checks."""
import unittest
import numpy as np
from scipy.stats import chi2,norm
import core
from core import ref,legacy

BOX={'temperature_min':8.,'temperature_max':43.,'soc_min':.15,'soc_max':.85,'power_max':3.,'cumulative_charge_max':18.,'cumulative_discharge_max':18.}

class Invariants(unittest.TestCase):
    def test_nested_features_preserve_all_original_anchors(self):
        s,t,u,_,_=ref.anchor_system()
        self.assertLess(abs(core.basis(s,t,u)).max(),1e-14)
        self.assertGreater(ref.baseline(s,u).max(),9.)

    def test_soc_terms_have_initial_state_information(self):
        u=np.tile(np.r_[np.ones(6),-np.ones(6)],(2,1));z=core.basis(np.array([.5,.7]),np.array([20.,20.]),u)
        np.testing.assert_array_equal(z[0,:,4:6],0.)
        self.assertGreater(abs(z[1,:,4:6]).max(),0.)
        np.testing.assert_allclose(z[0,:,:4],z[1,:,:4])

    def test_cd_and_order_area_are_distinct(self):
        u=np.array([np.r_[np.ones(6),-np.ones(6)],np.r_[-np.ones(6),np.ones(6)]])
        z=core.basis(np.full(2,.5),np.full(2,20.),u)
        self.assertAlmostEqual(z[0,-1,6],z[1,-1,6])
        self.assertAlmostEqual(z[0,-1,3],-z[1,-1,3])
        self.assertGreater(abs(z[0,-1,3]),0.)

    def test_increment_formula_matches_trajectory_difference(self):
        rg=np.random.default_rng(101);b=ref.make_bank(rg,100);beta=rg.normal(0,.01,7)
        u=b.u0;dc=ref.DT*np.maximum(u,0);dd=ref.DT*np.maximum(-u,0)
        cp=np.cumsum(dc,axis=1)-dc;dp=np.cumsum(dd,axis=1)-dd
        tc=((b.temperature-20)/10)[:,None];s=(b.s0-.5)[:,None]
        charge=.93+beta[1]*tc+beta[4]*s+(beta[6]-beta[3])*dp/10
        invdis=1/.94-beta[0]-beta[2]*tc-beta[5]*s-(beta[6]+beta[3])*cp/10
        trajectory=ref.baseline(b.s0,u)+core.basis(b.s0,b.temperature,u)@beta
        inc=np.diff(np.c_[ref.CAPACITY*b.s0,trajectory],axis=1)
        np.testing.assert_allclose(inc,dc*charge-dd*invdis,rtol=1e-11,atol=3e-15)

    def test_constrained_fit_and_conservative_controls(self):
        rg=np.random.default_rng(102);b=ref.make_bank(rg,100);b.temperature=rg.uniform(8,43,100)
        z=core.response(b);y=rg.normal(0,2,100)
        m=core.fit_gray(z,y,.04,'gray7',BOX,True)
        self.assertGreaterEqual(m.min_slack,-1e-8)
        ev=core.evaluate(m,b,1.,False,ref.anchor_system()[-1])
        self.assertEqual(ev['increment_violation_rate'],0.)
        self.assertEqual(ev['operating_violation_rate'],0.)

    def test_gray4_recovers_archived_unconstrained_fit(self):
        rg=np.random.default_rng(103);b=ref.make_bank(rg,50);z=core.response(b);y=rg.normal(0,.03,50)
        m=core.fit_gray(z,y,.04,'gray4',BOX,False)
        expected=np.linalg.solve(z[:,:4].T@z[:,:4]+.04**2*np.diag([1,1,1,4]),z[:,:4].T@y)
        np.testing.assert_allclose(m.coefficients[:4],expected,rtol=1e-12,atol=1e-12)
        np.testing.assert_array_equal(m.coefficients[4:],0.)

    def test_convex_direction_mixture_preserves_constraints(self):
        rg=np.random.default_rng(104);b=ref.make_bank(rg,70);z=core.response(b);y=rg.normal(0,.3,70)
        a=core.fit_gray(z,y,.04,'gray4',BOX);c=[core.fit_gray(z,y,.04,k,BOX) for k in ['gray6_soc','gray7']]
        for weights in [[0,0],[.3,.5],[0,1],[1,0]]:
            mixed=core.mix_models(a,c,weights,BOX)
            self.assertGreaterEqual(mixed.min_slack,-1e-8)
        with self.assertRaises(ValueError):core.mix_models(a,c,[.7,.7],BOX)

    def test_outside_box_rejected(self):
        b=ref.make_bank(np.random.default_rng(105),3);b.s0[0]=.99
        with self.assertRaises(ValueError):core.validate_box(b,BOX)

    def test_contrast_allocation_optimizes_fixed_variance(self):
        w=np.array([.5,.5]);d=np.array([.1,1.]);counts=core.allocate(w,d,.04,9,'contrast')
        possibilities=[np.array([i,9-i]) for i in range(1,9)]
        objective=lambda n:float(np.sum(w**2*d**2*.04**2/n))
        self.assertLessEqual(objective(counts),min(map(objective,possibilities))+1e-15)
        self.assertEqual(counts.sum(),9)
        self.assertTrue(np.all(counts>=1))

    def test_scalar_bound_arithmetic(self):
        p=np.array([.2,-.1]);q=np.array([0.,0.]);y=np.array([.3,.2]);n=np.array([2,3]);w=np.array([.5,.5]);sigma=.04
        d=core.scalar_bound(p,q,y,n,w,sigma,.025,0.)
        self.assertAlmostEqual(d['estimate'],float(w@((p-y)**2-(q-y)**2)))
        self.assertAlmostEqual(d['radius'],norm.ppf(.975)*2*np.sqrt(np.sum(w*w*p*p*sigma*sigma/n)))

    def test_direction_bound_uniform_on_joint_event(self):
        rg=np.random.default_rng(106);d=rg.normal(0,.05,(12,2));p=rg.normal(0,.03,12);truth=rg.normal(0,.03,12)
        w=np.full(12,1/12);n=np.full(12,4);m=core.direction_moments(d,p,truth,n,w,.04,.025)
        # Move the estimated moment by a vector strictly inside its confidence ellipsoid.
        eigenvectors,eigvals=None,None
        eig,vec=np.linalg.eigh(m['covariance']);m['mean']=m['mean']+vec[:,1]*np.sqrt(m['chi2']*eig[1])*.8
        for a in np.linspace(0,1,11):
            for b in np.linspace(0,1-a,11):
                lam=np.array([a,b]);candidate=p+d@lam
                actual=float(w@((candidate-truth)**2-(p-truth)**2))
                self.assertGreaterEqual(core.direction_bound(lam,m)['upper']+1e-14,actual)

    def test_zero_direction_abstains(self):
        z=np.zeros((12,1));m=core.direction_moments(z,np.ones(12),np.zeros(12),np.ones(12),np.full(12,1/12),.04,.025)
        decision=core.choose_direction(m,1e-5)
        self.assertEqual(m['rank'],0);self.assertFalse(decision['accepted'])
        np.testing.assert_array_equal(decision['deployed_weights'],[0.])

    def test_exact_1d_choice_minimizes_convex_upper(self):
        rg=np.random.default_rng(107);d=rg.normal(0,.1,(12,1));p=np.zeros(12);truth=d[:,0]*.6
        m=core.direction_moments(d,p,truth,np.full(12,5),np.full(12,1/12),.04,.025)
        decision=core.choose_direction(m,0.)
        grid=[core.direction_bound([a],m)['upper'] for a in np.linspace(0,1,10001)]
        self.assertLessEqual(decision['upper'],min(grid)+1e-10)

    def test_costs_count_direct_pairs_once_and_two_rollouts(self):
        rows=core.cost_rows(1,'weak',3,'method',{'fit':['a','b'],'cert':['c']},'suite')
        self.assertEqual(sum(r['physical_rollouts'] for r in rows),6)
        with self.assertRaises(AssertionError):core.cost_rows(1,'weak',3,'method',{'fit':['a','b'],'cert':['a']},'suite')

if __name__=='__main__':unittest.main()
