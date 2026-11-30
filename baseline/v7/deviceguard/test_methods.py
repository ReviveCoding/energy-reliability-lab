from __future__ import annotations
import os
for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[_key]='1'
import sys
sys.dont_write_bytecode=True
import copy,json,unittest
from pathlib import Path
import numpy as np
from methods import (v5,v6,generated,observable_metadata,collect_pilot,fit_correction,
    correction_inputs,prediction_delta,evaluate,digest_arrays,ridge_prior)


class Invariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=json.loads((Path(__file__).parent/'protocol.json').read_text())
        cls.r=cls.c['study']['response_types']['heterogeneous']
        cls.ch,cls.trans,cls.w,_,_=v5.public_model(9914103,770000,'ar1',cls.c,.65)
        cls.data=generated(9914103,770010,32,'ar2',True,True,cls.c,cls.r)
        cls.qd=v5.query_data(9914103,770020,cls.data,cls.ch,cls.c)
        cls.plan=v6.sentinel_plan(9914103,770030,cls.data,cls.qd,cls.c)
        cls.meta=observable_metadata(cls.data,cls.ch,cls.w,cls.trans,cls.qd,cls.c)
        cls.rows,cls.receipt=collect_pilot(cls.data,cls.ch,cls.w,cls.trans,cls.qd,cls.plan,cls.c)
        cls.model,_=fit_correction(cls.rows,cls.c)
        _,cls.base,cls.y=v6.baseline_prediction(cls.data,cls.ch,cls.w,cls.trans)

    def test_ridge_recovers_prior_when_design_has_no_information(self):
        prior=np.array([1.,-2.]);result=ridge_prior(np.zeros((8,2)),np.arange(8.),.1,prior)
        np.testing.assert_array_equal(result,prior)

    def test_sensitivity_retains_exact_age_and_shared_calendar_structure(self):
        np.testing.assert_array_equal(self.meta['base_score'],
            np.stack([q[3].ravel() for q in self.qd['query']])*v5.sensitivity(self.data,self.w,self.trans).ravel()[None]**2)
        beta=v6.true_response(self.data,self.trans,self.c,self.r)
        np.testing.assert_array_equal(beta[:,0],beta[:,1]);self.assertGreater(np.ptp(beta),0.)

    def test_metadata_and_plan_do_not_read_latent_values_labels_or_future_queries(self):
        d=copy.deepcopy(self.data);q=copy.deepcopy(self.qd)
        d.y[:]=np.nan;d.history[:]=np.nan;d.weather[:]=np.nan;d.current[:]=np.nan;d.family='do-not-read'
        for z in q['readings']:z[:]=np.nan
        other=observable_metadata(d,self.ch,self.w,self.trans,q,self.c)
        for k in self.meta:np.testing.assert_array_equal(self.meta[k],other[k])
        self.assertEqual(v6.sentinel_plan(9914103,770030,d,q,self.c),self.plan)

    def test_unassigned_pilot_labels_and_readings_cannot_change_fit(self):
        d=copy.deepcopy(self.data);q=copy.deepcopy(self.qd)
        labels=np.zeros(d.y.shape,bool);reads=[np.zeros(d.observed.shape,bool) for _ in range(2)]
        for p in self.plan:
            labels[p['household_index'],p['window'],p['case']]=True
            reads[p['source']].ravel()[p['position']]=True
        d.y[~labels]=1e90
        for s in range(2):q['readings'][s][~reads[s]]=1e90
        rows,receipt=collect_pilot(d,self.ch,self.w,self.trans,q,self.plan,self.c)
        model,_=fit_correction(rows,self.c)
        self.assertEqual(model['digest'],self.model['digest']);self.assertEqual(receipt,self.receipt)

    def test_fit_audit_households_are_disjoint_and_counts_are_16_not_384(self):
        fit={r['household_id'] for r in self.rows if r['phase']=='fit'}
        audit={r['household_id'] for r in self.rows if r['phase']=='audit'}
        self.assertEqual(len(fit),16);self.assertEqual(len(audit),16);self.assertFalse(fit&audit)
        self.assertEqual(len(self.rows),768)

    def test_audit_values_cannot_change_channel_or_residual_multiplier(self):
        rows=copy.deepcopy(self.rows)
        for r in rows:
            if r['phase']=='audit':r['reading']+=10.;r['residual']-=5.
        model,_=fit_correction(rows,self.c)
        np.testing.assert_array_equal(model['channel'],self.model['channel'])
        np.testing.assert_array_equal(model['multiplier'],self.model['multiplier'])
        self.assertFalse(np.array_equal(model['gain_scale'],self.model['gain_scale']))

    def test_channel_fit_does_not_use_target_labels(self):
        rows=copy.deepcopy(self.rows)
        for r in rows:r['residual']+=50.
        model,_=fit_correction(rows,self.c)
        np.testing.assert_array_equal(model['channel'],self.model['channel'])

    def test_pilot_costs_deduplicate_labels_and_include_all_queries(self):
        unique={(r['household_index'],r['window'],r['case']) for r in self.rows}
        self.assertEqual(self.receipt['unique_labels'],len(unique))
        self.assertEqual(self.receipt['label_cost'],2*len(unique))
        self.assertEqual(self.receipt['query_cost'],1536.)
        self.assertEqual(self.receipt['total_upfront_cost'],1536.+2*len(unique))

    def test_pilot_queries_respect_deadline_and_known_randomization_probability(self):
        for r in self.rows:
            self.assertLessEqual(r['arrival_time'],r['deadline'])
            self.assertAlmostEqual(r['selection_probability']*r['eligible_cases_in_stratum'],1.)

    def test_pointwise_loss_identity_for_corrected_pilot_updates(self):
        for r in self.rows:
            resid,d=r['residual'],r['corrected_delta']
            self.assertAlmostEqual(resid**2-(resid-d)**2,r['corrected_actual_gain'],places=12)

    def test_value_scale_preserves_within_state_age_calendar_ratio(self):
        _,_,score=correction_inputs(self.meta,self.model,self.c)
        for s in range(2):
            for state in range(3):
                mask=self.meta['state']==state
                np.testing.assert_allclose(score[s,mask],self.model['gain_scale'][s,state]*self.meta['base_score'][s,mask])

    def test_noquery_for_negative_calibrated_values_and_deducted_pilot_budget(self):
        choice=v6.actions(np.full_like(self.meta['base_score'],-1.),self.meta,[1,3],4000,.02,
                           self.receipt['total_upfront_cost'],'total_cap')
        self.assertTrue(np.all(choice==-1))
        choice=v6.actions(np.ones_like(self.meta['base_score']),self.meta,[1,3],4000,0.,
                           self.receipt['total_upfront_cost'],'total_cap')
        cost=np.array([1,3])[choice[choice>=0]].sum()
        self.assertEqual(cost+self.receipt['total_upfront_cost'],4000)

    def test_fitted_evaluation_equals_readonly_v6(self):
        choice=v6.actions(self.meta['base_score'],self.meta,[1,3],1000,0.,0.,'total_cap')
        result,_=evaluate(self.base,self.y,self.meta,self.qd,choice,self.c,'fitted')
        old=v6.evaluate(self.data,self.ch,self.w,self.trans,self.qd,choice,self.c)
        for key,value in old.items():self.assertAlmostEqual(result[key],value,places=13)

    def test_identity_correction_exactly_recovers_fitted_updater(self):
        identity={'channel':np.zeros(6),'multiplier':np.array([1.,1.,1.,0.]),'gain_scale':np.ones((2,3))}
        for source in range(2):
            pos=np.arange(self.base.size)
            a=prediction_delta(self.meta,self.qd['readings'],source,pos,'fitted',self.c)
            b=prediction_delta(self.meta,self.qd['readings'],source,pos,'corrected',self.c,identity)
            np.testing.assert_array_equal(a,b)

    def test_fixed_query_updater_factorial_masks_costs_and_trace_positions_match(self):
        oracle,tq=v6.oracle_scores(self.data,self.ch,self.w,self.trans,self.qd,
                                  v6.true_channel('ar2',self.c),self.c,self.r)
        choice=v5.choose(oracle['oracle_signed_true_innovation'],[1,3],self.meta['eligible'],1000,
                          self.meta['priority'],False,0.)
        a,ta=evaluate(self.base,self.y,self.meta,self.qd,choice,self.c,'fitted',trace_count=16)
        b,tb=evaluate(self.base,self.y,self.meta,self.qd,choice,self.c,'oracle_true_centered',true_queries=tq,trace_count=16)
        self.assertEqual(a['choice_sha256'],b['choice_sha256']);self.assertEqual(a['actual_deployment_cost'],1000.)
        self.assertEqual(b['actual_deployment_cost'],1000.)
        self.assertEqual([(r['position'],r['source']) for r in ta],[(r['position'],r['source']) for r in tb])

    def test_unselected_test_measurements_cannot_change_evaluation(self):
        choice=v6.actions(self.meta['base_score'],self.meta,[1,3],1000,0.,0.,'total_cap')
        q=copy.deepcopy(self.qd)
        for s in range(2):q['readings'][s].ravel()[choice!=s]=np.nan
        a,_=evaluate(self.base,self.y,self.meta,self.qd,choice,self.c,'corrected',self.model)
        b,_=evaluate(self.base,self.y,self.meta,q,choice,self.c,'corrected',self.model)
        self.assertEqual(a,b)

    def test_null_oracle_signed_score_nonpositive_but_factorial_is_explicitly_forced(self):
        r=self.c['study']['response_types']['null']
        d=generated(9914103,771010,8,'ar2',True,True,self.c,r)
        q=v5.query_data(9914103,771020,d,self.ch,self.c)
        score,_=v6.oracle_scores(d,self.ch,self.w,self.trans,q,v6.true_channel('ar2',self.c),self.c,r)
        self.assertTrue(np.all(score['oracle_signed_true_innovation']<=1e-15))
        choice=v5.choose(score['oracle_signed_true_innovation'],[1,3],q['eligible'],100,q['priority'],False,0.)
        self.assertEqual(np.array([1,3])[choice[choice>=0]].sum(),100)

    def test_query_trace_gain_reconstructs_selected_squared_error_change(self):
        choice=v6.actions(self.meta['base_score'],self.meta,[1,3],1000,.02,0.,'total_cap')
        _,trace=evaluate(self.base,self.y,self.meta,self.qd,choice,self.c,'corrected',self.model,trace_count=16)
        for r in trace:
            old=(r['target']-r['baseline'])**2
            new=(r['target']-r['baseline']-r['delta'])**2
            self.assertAlmostEqual(old-new,r['actual_gain'],places=12)

    def test_pilot_digest_cannot_change_during_test_scoring(self):
        before=self.model['digest'];correction_inputs(self.meta,self.model,self.c)
        self.assertEqual(before,digest_arrays(self.model['channel'],self.model['multiplier'],self.model['gain_scale']))

    def test_privacy_scope_and_training_normalizer_are_explicit(self):
        p=v6.train_privacy(self.c)
        self.assertAlmostEqual(p['training_recipe_epsilon'],5.22478195876979,places=10)
        self.assertEqual(self.c['private_mechanism']['fixed_public_normalizer'],48.)
        self.assertIn('not household-DP',self.c['study']['privacy_scope'])


if __name__=='__main__':unittest.main()
