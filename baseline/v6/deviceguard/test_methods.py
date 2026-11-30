from __future__ import annotations
import os
for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[_key]='1'
import copy,json,unittest
from pathlib import Path
import numpy as np
from methods import (v5,v4,generated,true_channel,true_response,strata,sentinel_plan,
    observe_sentinel,baseline_prediction,score_inputs,actions,evaluate,oracle_scores,train_privacy)


class Invariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=json.loads((Path(__file__).parent/'protocol.json').read_text())
        cls.r=cls.c['study']['response_types']['heterogeneous']
        cls.ch,cls.trans,cls.w,cls.public,cls.ids=v5.public_model(9910103,770000,'ar1',cls.c,.65)
        cls.data=generated(9910103,770010,32,'ar1',True,True,cls.c,cls.r)
        cls.qd=v5.query_data(9910103,770020,cls.data,cls.ch,cls.c)
        cls.plan=sentinel_plan(9910103,770030,cls.data,cls.qd,cls.c)

    def test_true_stationary_covariances_are_psd_and_unit_diagonal(self):
        for family in ['ar1','seasonal','ar2']:
            S=true_channel(family,self.c)['S']
            np.testing.assert_allclose(S,S.T);np.testing.assert_allclose(np.diag(S),1.)
            self.assertGreater(np.linalg.eigvalsh(S).min(),0.)

    def test_true_ar2_yule_walker_recurrence(self):
        S=true_channel('ar2',self.c)['S'];a=self.c['processes']['ar2_phi1'];b=self.c['processes']['ar2_phi2']
        self.assertAlmostEqual(S[0,1],a/(1-b))
        np.testing.assert_allclose(S[0,2:],a*S[0,1:-1]+b*S[0,:-2])

    def test_true_response_shared_calendar_not_new_household_coefficients(self):
        beta=true_response(self.data,self.trans,self.c,self.r)
        np.testing.assert_array_equal(beta[:,0],beta[:,1])
        self.assertGreater(float(np.ptp(beta)),0.)

    def test_null_target_weather_response_and_oracle_noquery(self):
        r=self.c['study']['response_types']['null'];d=generated(9910103,771010,8,'ar2',True,True,self.c,r)
        q=v5.query_data(9910103,771020,d,self.ch,self.c)
        score,_=oracle_scores(d,self.ch,self.w,self.trans,q,true_channel('ar2',self.c),self.c,r)
        self.assertTrue(np.all(true_response(d,self.trans,self.c,r)==0))
        self.assertTrue(np.all(score['oracle_signed_true_innovation']<=1e-15))
        choice=actions(score['oracle_signed_true_innovation'],q,[1,3],100,0.,0.,'deployment_cap')
        self.assertTrue(np.all(choice==-1))

    def test_fitted_derivative_matches_finite_difference(self):
        m,_,_=baseline_prediction(self.data,self.ch,self.w,self.trans)
        x,_=v5.transform(v5.features(self.data,m),self.data.y,self.trans)
        x2,_=v5.transform(v5.features(self.data,m+1e-5),self.data.y,self.trans)
        numeric=np.einsum('shwtd,d->shwt',x2-x,self.w)/1e-5
        np.testing.assert_allclose(numeric,v5.sensitivity(self.data,self.w,self.trans),rtol=1e-8,atol=1e-9)

    def test_exact_pointwise_loss_identity_and_negative_overreaction(self):
        rng=np.random.default_rng(19);y,f,change=rng.normal(size=(3,100))
        np.testing.assert_allclose((y-f)**2-(y-f-change)**2,2*(y-f)*change-change**2,atol=1e-14)
        self.assertLess(2*3*1-3**2,0.)

    def test_oracle_signed_gain_monte_carlo_conditional_innovation(self):
        # Conditional W,Z Gaussian covariance; a fixed baseline offset cancels
        # in expectation because the true innovation has zero mean.
        rng=np.random.default_rng(901);n=180000;cov=.45;varz=1.3;varw=.8
        z=rng.normal(0,np.sqrt(varz),n);w=cov/varz*z+rng.normal(0,np.sqrt(varw-cov*cov/varz),n)
        beta=.7;s=1.1;y=beta*w+rng.normal(0,.2,n);base=np.full(n,.3);delta=s*cov/varz*z
        gain=2*(y-base)*delta-delta**2;target=(2*s*beta-s*s)*cov*cov/varz
        self.assertLess(abs(gain.mean()-target),4*gain.std(ddof=1)/np.sqrt(n))

    def test_random_plan_does_not_read_outcomes_or_values(self):
        d=copy.deepcopy(self.data);q=copy.deepcopy(self.qd)
        d.y[:]=1e100;d.weather[:]=-1e100
        for x in q['readings']:x[:]=np.nan
        plan=sentinel_plan(9910103,770030,d,q,self.c)
        self.assertEqual(plan,self.plan)

    def test_sentinel_unobserved_values_and_labels_do_not_affect_estimates(self):
        d=copy.deepcopy(self.data);q=copy.deepcopy(self.qd);n=16
        stats=observe_sentinel(d,self.ch,self.w,self.trans,q,self.plan,n,2.,self.c)
        labels=np.zeros(d.y.shape,bool);reads=[np.zeros(d.observed.shape,bool) for _ in range(2)]
        for p in self.plan:
            if p['household_index']>=n:continue
            labels[p['household_index'],p['window'],p['case']]=True
            reads[p['source']].ravel()[p['position']]=True
        d.y[~labels]=1e100
        for source in range(2):q['readings'][source][~reads[source]]=1e100
        stats2=observe_sentinel(d,self.ch,self.w,self.trans,q,self.plan,n,2.,self.c)
        self.assertEqual(stats['digest'],stats2['digest'])
        self.assertEqual(stats['receipt'],stats2['receipt'])

    def test_unique_target_label_cost_deduplicates_sources_and_states(self):
        result=observe_sentinel(self.data,self.ch,self.w,self.trans,self.qd,self.plan,16,2.,self.c)
        labels={(x['household_index'],x['window'],x['case']) for x in result['queries']}
        self.assertEqual(result['receipt']['unique_labels'],len(labels))
        self.assertEqual(result['receipt']['label_cost'],2*len(labels))
        self.assertLessEqual(len(labels),len(result['queries']))

    def test_household_units_and_nested_pilot_costs(self):
        small=observe_sentinel(self.data,self.ch,self.w,self.trans,self.qd,self.plan,16,2.,self.c)
        large=observe_sentinel(self.data,self.ch,self.w,self.trans,self.qd,self.plan,32,2.,self.c)
        self.assertTrue(np.all(small['counts']<=16));self.assertTrue(np.all(large['counts']<=32))
        self.assertGreater(large['receipt']['total_upfront_cost'],small['receipt']['total_upfront_cost'])
        self.assertTrue(np.all(small['lower']<=small['mean']))

    def test_sentinel_deadline_and_sampling_probabilities(self):
        for p in self.plan:
            s=p['source'];i=p['position']
            self.assertTrue(self.qd['eligible'][s,i]);self.assertLessEqual(self.qd['arrival'][s,i],self.qd['deadline'][i])
            self.assertGreater(p['selection_probability'],0.)
            self.assertAlmostEqual(p['selection_probability']*p['eligible_cases_in_stratum'],1.)

    def test_noquery_for_negative_values_and_price_dominance(self):
        score=np.full((2,self.data.observed.size),-.1)
        for basis in ['deployment_cap','total_cap']:
            choice=actions(score,self.qd,[1,3],200,.1,20,basis)
            self.assertTrue(np.all(choice==-1))

    def test_total_budget_debits_query_and_label_cost(self):
        score=np.ones((2,self.data.observed.size))
        choice=actions(score,self.qd,[1,3],200,0.,157.,'total_cap')
        spent=np.array([1,3])[choice[choice>=0]].sum()
        self.assertLessEqual(spent+157,200);self.assertEqual(spent,43)

    def test_unaffordable_pilot_marked_infeasible_not_free(self):
        score=np.ones((2,self.data.observed.size))
        self.assertIsNone(actions(score,self.qd,[1,3],200,0.,201.,'total_cap'))

    def test_optional_filter_exactly_preserves_legacy_greedy_actions(self):
        rng=np.random.default_rng(77)
        for n in [5,23,101]:
            scores=rng.choice([-.2,0.,.1,.3,1.],size=(2,n));eligible=rng.random((2,n))>.3
            priority=rng.random(n);qd={'eligible':eligible,'priority':priority}
            for budget in [0,1,2,7,31]:
                for price in [0.,.1,.3]:
                    expected=v5.choose(scores,[1,3],eligible,budget,priority,True,price)
                    actual=actions(scores,qd,[1,3],budget,price,0.,'deployment_cap')
                    np.testing.assert_array_equal(actual,expected)

    def test_learner_scores_do_not_use_test_outcomes(self):
        stat=observe_sentinel(self.data,self.ch,self.w,self.trans,self.qd,self.plan,16,2.,self.c)
        mean=np.ones((2,20));low=mean-.1
        scores=score_inputs(self.data,self.ch,self.w,self.trans,self.qd,mean,low,stat,stat)
        d=copy.deepcopy(self.data);d.y[:]=1e100;d.weather[:]=-1e100
        scores2=score_inputs(d,self.ch,self.w,self.trans,self.qd,mean,low,stat,stat)
        for name in scores:np.testing.assert_array_equal(scores[name],scores2[name])

    def test_rank_fitted_fitted_equals_v5_sensitivity(self):
        score,_=oracle_scores(self.data,self.ch,self.w,self.trans,self.qd,true_channel('ar1',self.c),self.c,self.r)
        old=np.stack([q[3].ravel() for q in self.qd['query']])*v5.sensitivity(self.data,self.w,self.trans).ravel()[None]**2
        np.testing.assert_array_equal(score['rank_fitted_response_fitted_channel'],old)

    def test_fast_evaluation_matches_full_feature_recomputation(self):
        score=np.stack([q[3].ravel() for q in self.qd['query']]);choice=actions(score,self.qd,[1,3],333,0.,0.,'deployment_cap')
        fast=evaluate(self.data,self.ch,self.w,self.trans,self.qd,choice,self.c)
        mean,_,y=baseline_prediction(self.data,self.ch,self.w,self.trans);updated=mean.copy()
        for s,q in enumerate(self.qd['query']):
            mask=(choice==s).reshape(mean.shape)
            value=mean+q[2]*(self.qd['readings'][s]-q[1]);updated[mask]=value[mask]
        x,_=v5.transform(v5.features(self.data,updated),self.data.y,self.trans);slow,_,_=v5.losses(self.w,x,y)
        for name in slow:self.assertAlmostEqual(fast[name],slow[name],places=13)

    def test_nominal_training_privacy_is_explicitly_not_sentinel_privacy(self):
        p=train_privacy(self.c)
        self.assertAlmostEqual(p['training_recipe_epsilon'],5.22478195876979,places=10)
        self.assertIn('no DP protection',p['sentinel_privacy'])


if __name__=='__main__':unittest.main()
