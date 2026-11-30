from __future__ import annotations
import os
for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
import sys
sys.dont_write_bytecode=True
import copy,importlib.util,json,unittest
from pathlib import Path
import numpy as np
from methods import (HERE,PROJECT,v7,v6,v5,generated,observable_metadata,collect_pilot,fit_correction,
    correction_inputs,prediction_delta,evaluate,digest_arrays,ridge_prior,fit_coherent,
    coherent_inputs,pilot_screen,pilot_worst_case_cost)

_spec=importlib.util.spec_from_file_location('deviceguard_v7_invariants_readonly',PROJECT/'v7/deviceguard/test_methods.py')
_old=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_old)
LegacyInvariants=_old.Invariants


class CoherentInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=json.loads((HERE/'protocol.json').read_text())
        cls.r=cls.c['study']['response_types']['heterogeneous']
        cls.ch,cls.trans,cls.w,cls.public,_=v5.public_model(9918103,880000,'ar1',cls.c,.65)
        cls.data=generated(9918103,880010,32,'ar2',True,True,cls.c,cls.r)
        cls.qd=v5.query_data(9918103,880020,cls.data,cls.ch,cls.c)
        cls.plan=v6.sentinel_plan(9918103,880030,cls.data,cls.qd,cls.c)
        cls.meta=observable_metadata(cls.data,cls.ch,cls.w,cls.trans,cls.qd,cls.c)
        cls.rows,cls.receipt=collect_pilot(cls.data,cls.ch,cls.w,cls.trans,cls.qd,cls.plan,cls.c)
        cls.model,_=fit_correction(cls.rows,cls.c)
        cls.coherent,cls.moments=fit_coherent(cls.rows,cls.c)
        _,cls.base,cls.y=v6.baseline_prediction(cls.data,cls.ch,cls.w,cls.trans)

    def test_contraction_is_bounded_and_uses_same_q_for_update_and_value(self):
        q,score=coherent_inputs(self.meta,self.coherent)
        self.assertTrue(np.all((q>=0)&(q<=1)))
        expected=(2*q*self.coherent['a'][:,self.meta['state']]-q*q*self.coherent['b'][:,self.meta['state']])*self.meta['base_score']
        np.testing.assert_allclose(score,expected,rtol=1e-14,atol=1e-14)
        for source in range(2):
            pos=np.arange(self.base.size)
            d=prediction_delta(self.meta,self.qd['readings'],source,pos,'coherent',self.c,coherent_model=self.coherent)
            old=prediction_delta(self.meta,self.qd['readings'],source,pos,'fitted',self.c)
            np.testing.assert_array_equal(d,q[source]*old)

    def test_audit_outcomes_cannot_change_fitted_q(self):
        rows=copy.deepcopy(self.rows)
        for r in rows:
            if r['phase']=='audit':r['residual']+=100.
        other,_=fit_coherent(rows,self.c)
        np.testing.assert_array_equal(other['q'],self.coherent['q'])
        self.assertFalse(np.array_equal(other['a'],self.coherent['a']))

    def test_negative_cross_moment_contracts_to_zero(self):
        rows=copy.deepcopy(self.rows)
        for r in rows:r['residual']=-r['fitted_delta']
        other,_=fit_coherent(rows,self.c)
        np.testing.assert_array_equal(other['q'],np.zeros((2,3)))
        _,score=coherent_inputs(self.meta,other)
        np.testing.assert_array_equal(score,np.zeros_like(score))

    def test_pilot_bound_is_preknown_and_actual_cost_below_it(self):
        self.assertEqual(pilot_worst_case_cost(self.c),3072.)
        self.assertLessEqual(self.receipt['total_upfront_cost'],pilot_worst_case_cost(self.c))

    def test_zero_source_values_reject_before_pilot(self):
        meta=copy.deepcopy(self.meta);meta['base_score'][:]=0
        result=pilot_screen(meta,self.c,.5,.02,self.base.size)
        self.assertFalse(result['screen_pass'])
        self.assertEqual(result['source_modeled_deployment_cost'],0)

    def test_source_screen_cannot_read_outcomes_latent_values_or_queries(self):
        q=v5.query_data(9918103,880040,self.public,self.ch,self.c)
        m=observable_metadata(self.public,self.ch,self.w,self.trans,q,self.c)
        a=pilot_screen(m,self.c,.5,.02,m['base_score'].shape[1])
        d=copy.deepcopy(self.public);bad=copy.deepcopy(q)
        d.y[:]=np.nan;d.history[:]=np.nan;d.weather[:]=np.nan;d.current[:]=np.nan;d.family='hidden'
        for z in bad['readings']:z[:]=np.nan
        m2=observable_metadata(d,self.ch,self.w,self.trans,bad,self.c)
        self.assertEqual(a,pilot_screen(m2,self.c,.5,.02,m2['base_score'].shape[1]))

    def test_mean_only_multiplier_only_identity_and_zero_are_exact(self):
        identity={'channel':np.zeros(6),'multiplier':np.array([1.,1.,1.,0.]),'gain_scale':np.ones((2,3))}
        for source in range(2):
            pos=np.arange(self.base.size)
            fitted=prediction_delta(self.meta,self.qd['readings'],source,pos,'fitted',self.c)
            for kind in ['mean_only','multiplier_only','corrected']:
                d=prediction_delta(self.meta,self.qd['readings'],source,pos,kind,self.c,identity)
                np.testing.assert_array_equal(d,fitted)
            d=prediction_delta(self.meta,self.qd['readings'],source,pos,'zero',self.c)
            np.testing.assert_array_equal(d,np.zeros_like(fitted))

    def test_same_mask_ablation_costs_hashes_and_baseline_immutability(self):
        choice=v6.actions(self.meta['base_score'],self.meta,[1,3],4000,.02,self.receipt['total_upfront_cost'],'total_cap')
        before=digest_arrays(self.base)
        records=[evaluate(self.base,self.y,self.meta,self.qd,choice,self.c,kind,self.model,
            coherent_model=self.coherent)[0] for kind in self.c['study']['ablation_updaters']]
        self.assertEqual(len({r['choice_sha256'] for r in records}),1)
        self.assertEqual(len({r['actual_deployment_cost'] for r in records}),1)
        self.assertEqual(before,digest_arrays(self.base))
        self.assertAlmostEqual(records[4]['mse_mean'],float(np.mean((self.base-self.y[None])**2)),places=13)

    def test_v7_fitted_and_corrected_evaluations_preserved(self):
        choice=v6.actions(self.meta['base_score'],self.meta,[1,3],1000,.02,0.,'total_cap')
        for kind in ['fitted','corrected']:
            a,_=evaluate(self.base,self.y,self.meta,self.qd,choice,self.c,kind,self.model)
            b,_=v7.evaluate(self.base,self.y,self.meta,self.qd,choice,self.c,kind,self.model)
            self.assertEqual(a,b)

    def test_no_unselected_test_reading_enters_coherent_update(self):
        _,score=coherent_inputs(self.meta,self.coherent)
        choice=v6.actions(score,self.meta,[1,3],1000,.02,0.,'total_cap')
        bad=copy.deepcopy(self.qd)
        for source in range(2):bad['readings'][source].ravel()[choice!=source]=np.nan
        a,_=evaluate(self.base,self.y,self.meta,self.qd,choice,self.c,'coherent',coherent_model=self.coherent)
        b,_=evaluate(self.base,self.y,self.meta,bad,choice,self.c,'coherent',coherent_model=self.coherent)
        self.assertEqual(a,b)

    def test_optional_oracle_has_nonnegative_modeled_net_and_null_abstains(self):
        oracle,tq=v6.oracle_scores(self.data,self.ch,self.w,self.trans,self.qd,v6.true_channel('ar2',self.c),self.c,self.r)
        for key in ['oracle_signed_true_innovation','rank_true_response_true_channel']:
            score=oracle[key];choice=v6.actions(score,self.meta,[1,3],1000,.02,0.,'total_cap')
            p=np.flatnonzero(choice>=0);gain=score[choice[p],p]-.02*np.array([1,3])[choice[p]]
            self.assertTrue(np.all(gain>0))
        oracle,_=v6.oracle_scores(self.data,self.ch,self.w,self.trans,self.qd,v6.true_channel('ar2',self.c),self.c,
            self.c['study']['response_types']['null'])
        for key in ['oracle_signed_true_innovation','rank_true_response_true_channel']:
            choice=v6.actions(oracle[key],self.meta,[1,3],1000,0.,0.,'total_cap')
            self.assertTrue(np.all(choice==-1))

    def test_oracle_scores_do_not_use_realized_targets_or_latent_weather(self):
        oracle,_=v6.oracle_scores(self.data,self.ch,self.w,self.trans,self.qd,v6.true_channel('ar2',self.c),self.c,self.r)
        d=copy.deepcopy(self.data);d.y[:]=np.nan;d.weather[:]=np.nan;d.history[:]=np.nan;d.current[:]=np.nan
        q=copy.deepcopy(self.qd)
        for z in q['readings']:z[:]=np.nan
        other,_=v6.oracle_scores(d,self.ch,self.w,self.trans,q,v6.true_channel('ar2',self.c),self.c,self.r)
        for key in oracle:np.testing.assert_array_equal(oracle[key],other[key])

    def test_analytic_expected_gain_matches_gaussian_monte_carlo(self):
        rng=np.random.default_rng(9918181)
        s,beta,k,varz=.7,.9,.4,1.2
        z=np.sqrt(varz)*rng.normal(size=300000)
        target=k*z+.7*rng.normal(size=len(z));residual=beta*target+.6+.2*rng.normal(size=len(z))
        delta=s*k*z;gain=2*residual*delta-delta*delta
        expected=(2*s*beta-s*s)*k*k*varz
        self.assertLess(abs(float(gain.mean())-expected),6*float(gain.std(ddof=1))/np.sqrt(len(gain)))

    def test_model_digests_unchanged_after_test_scoring(self):
        before=self.coherent['digest'];coherent_inputs(self.meta,self.coherent)
        self.assertEqual(before,digest_arrays(self.coherent['q'],self.coherent['a'],self.coherent['b']))


if __name__=='__main__':unittest.main()
