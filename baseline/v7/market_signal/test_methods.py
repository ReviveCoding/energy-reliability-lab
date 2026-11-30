from __future__ import annotations
import os,sys
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
sys.dont_write_bytecode=True
import json,unittest
from pathlib import Path
import numpy as np
from sentinel import (old6,worlds,draw_observations,event_contract,with_contract,prepare_candidates,decide,
    empirical_bernstein_upper,stop_acquisition,policy_record,required_labels,forecast_hash,normalize)
from market import ridge_candidate_pools,select_ridge_pool,evaluation_oracle,risk
from offline import old4,mix_trees,diagnose
from primary_analysis import holm

ROOT=Path(__file__).resolve().parent;CFG=json.loads((ROOT/'config.json').read_text())


class Invariants(unittest.TestCase):
    def setUp(self):
        self.cfg=CFG['sentinel'];self.A,self.p0,self.worlds=worlds(self.cfg,'strong_control')
        self.counts=np.round(self.A*2048).astype(int);self.events=np.array([300,240,200,180,100,90,80,70,60])

    def test_common_event_contract_preserves_old_candidates(self):
        fit=draw_observations(self.worlds['prior_shift'],64,1)
        unsup=old6.unsupervised(self.counts,self.p0,self.events,self.cfg,1)
        Q0,r,_,_,six,eight,_=prepare_candidates(self.counts,self.p0,self.events,fit,self.cfg,unsup)
        original=old6.candidate_pool(unsup[1]['mature_baseline'],unsup[1]['spectral'],unsup[0],fit,self.cfg)
        self.assertEqual((len(six),len(eight)),(6,8))
        for name,item in eight.items():np.testing.assert_allclose(item['joint'].sum(1),r,rtol=0,atol=2e-15)
        for name,item in original.items():np.testing.assert_allclose(normalize(item['joint']),normalize(six[name]['joint']),rtol=0,atol=2e-15)
        np.testing.assert_allclose(Q0.sum(1),r,rtol=0,atol=2e-15)

    def test_p0_candidate_is_bayes_only_in_specific_law_world(self):
        r=event_contract(self.events,1.);Q=r[:,None]*self.p0[None]
        law=self.worlds['same_events_law_shift'];prior=self.worlds['prior_shift']
        entropy=-float(self.p0@np.log(self.p0));risk_law=-float(np.sum(law*np.log(normalize(Q))))
        self.assertAlmostEqual(risk_law,entropy,places=13)
        self.assertGreater(-float(np.sum(prior*np.log(normalize(Q)))),1.5)
        self.assertAlmostEqual(entropy,1.2749615025497216,places=13)

    def test_audit_events_and_labels_never_change_candidates(self):
        current=draw_observations(self.worlds['same_events_law_shift'],128,42)
        changed=current.copy();changed[1::2,0]=(changed[1::2,0]+2)%9;changed[1::2,1]=(changed[1::2,1]+1)%4
        _,_,p=decide(self.counts,self.p0,self.events,current,self.cfg)
        _,_,q=decide(self.counts,self.p0,self.events,changed,self.cfg)
        for K in (6,8):
            for name in p[K]:
                np.testing.assert_array_equal(p[K][name]['joint'],q[K][name]['joint'])
                self.assertEqual(p[K][name]['full_range'],q[K][name]['full_range'])

    def test_candidate_union_uses_actual_pool_size(self):
        current=draw_observations(self.worlds['same_events_law_shift'],128,43)
        _,diag,_=decide(self.counts,self.p0,self.events,current,self.cfg)
        a=diag['audit']['sentinel_eb6'];b=diag['audit']['sentinel_eb8'];M=len(self.cfg['current_label_budgets'])
        self.assertEqual(a['per_candidate_delta'],.05/(6*M));self.assertEqual(b['per_candidate_delta'],.05/(8*M))
        da={x['candidate']:x['upper'] for x in a['bounds']};db={x['candidate']:x['upper'] for x in b['bounds']}
        for name in da:self.assertGreaterEqual(db[name]+1e-12,da[name])

    def test_empirical_bound_rescaling(self):
        x=np.array([-.5,.2,.1,.8]);d=.01;b=2.;bound=empirical_bernstein_upper(x,b,d)
        target=x.mean()+np.sqrt(2*x.var(ddof=1)*np.log(2/d)/len(x))+7*b*np.log(2/d)/(3*(len(x)-1))
        self.assertAlmostEqual(bound,target)
        self.assertAlmostEqual(empirical_bernstein_upper(3*x+2,3*b,d),3*target+2)

    def test_same_events_still_indistinguishable_without_labels(self):
        one=draw_observations(self.worlds['prior_shift'],2048,27)
        two=draw_observations(self.worlds['same_events_law_shift'],2048,27)
        np.testing.assert_array_equal(one[:,0],two[:,0]);empty=np.empty((0,2),int)
        a,_,_=decide(self.counts,self.p0,np.bincount(one[:,0],minlength=9),empty,self.cfg)
        b,_,_=decide(self.counts,self.p0,np.bincount(two[:,0],minlength=9),empty,self.cfg)
        self.assertEqual({k:forecast_hash(v) for k,v in a.items()},{k:forecast_hash(v) for k,v in b.items()})

    def test_all_outputs_are_coherent_and_contract_positive(self):
        current=draw_observations(self.worlds['same_events_law_shift'],512,66)
        outputs,diag,_=decide(self.counts,self.p0,np.zeros(9,int),current,self.cfg)
        for Q in outputs.values():
            self.assertGreater(Q.min(),0);np.testing.assert_allclose(Q.sum(1),diag['event_contract'],atol=2e-15)
            self.assertLess(old6.v5.coherence(old6.v5.tree_from_full(Q.reshape(3,3,4))),3e-12)

    def test_unrestricted_law_gate_keeps_agnostic_baseline(self):
        r=np.array([.85,.15,0.]);Q0=np.array([[.05,.15],[.4,.1],[.1,.2]]);Q1=np.array([[.3,.1],[.05,.35],[.1,.1]])
        region=old6.v5.JointSet(np.zeros((3,2)),np.ones((3,2)),r,r);witness=r[:,None]*normalize(Q0)
        self.assertTrue(region.contains(witness));self.assertFalse(region.contains(Q0))
        alpha,_=old6.v5.robust_gate(Q0,Q1,region,[0,.25,.5,.75,1.],1e-6);self.assertEqual(alpha,0)

    def test_stop_does_not_request_postadoption_labels(self):
        requests=[];Q=np.full((9,4),1/36)
        def get(n):
            self.assertLessEqual(n,128);requests.append(n);return np.zeros((n,2),int)
        def decoder(prefix):
            yes=len(prefix)>=128;d=dict(adopted=yes,selected='p0_only' if yes else 'baseline',upper=-.01 if yes else 0.,candidate_count=8)
            return {'sentinel_eb8':Q},{'audit':{'sentinel_eb8':d}},{}
        result,trace=stop_acquisition(get,decoder,[0,32,128,512,2048],2048,'sentinel_eb8')
        self.assertEqual(requests,[32,128]);self.assertEqual(result[0],128);self.assertEqual(len(trace),2)

    def test_abstention_retains_acquisition_cost(self):
        Q=np.full((9,4),1/36);truth=Q;test=np.array([[0,0],[1,1]])
        record=policy_record(Q,512,{},self.cfg,truth,test,np.log(4),'stop_test',512,False,0.,'baseline')
        self.assertEqual(record['paid_but_abstained_labels'],512)
        self.assertAlmostEqual(record['objective_label_price_0_1']-np.log(4),.05)

    def test_future_labels_do_not_change_current_forecast(self):
        current=draw_observations(self.worlds['prior_shift'],512,26);changed=current.copy();changed[128:,1]=3
        a,_,_=decide(self.counts,self.p0,self.events,current[:128],self.cfg)
        b,_,_=decide(self.counts,self.p0,self.events,changed[:128],self.cfg)
        self.assertEqual({k:forecast_hash(v) for k,v in a.items()},{k:forecast_hash(v) for k,v in b.items()})

    def test_ridge_null_is_actual_prediction_fallback(self):
        n=900;rr=np.ones((4,n));wrong=rr+10;state=np.zeros_like(rr,int);y=np.ones(n)
        pools=ridge_candidate_pools(rr,{6400:wrong},{'old':wrong},{'old':(wrong,{'absolute_noaux':[wrong-wrong],
            'absolute_aux':[wrong-wrong],'paired_aux':[wrong-wrong],'absolute_shuffled':[wrong-wrong],'paired_shuffled':[wrong-wrong]})})
        pred,j,gamma,models,_=select_ridge_pool(rr,pools['ridge_aux_pool'],state,y,np.arange(110,510),np.arange(100),np.arange(520,700),CFG['market'],'mse')
        self.assertEqual(j,0);self.assertEqual(models,1);np.testing.assert_array_equal(pred,rr)

    def test_ridge_pool_test_labels_cannot_affect_selection(self):
        rng=np.random.default_rng(9915103);n=900;rr=rng.normal(size=(4,n));state=rng.integers(0,3,size=rr.shape);y=rng.normal(size=n)
        pool=[dict(name='null',direction=np.zeros_like(rr),inference_models=1),dict(name='a',direction=rng.normal(size=rr.shape),inference_models=2)]
        args=(rr,pool,state);tail=(np.arange(110,510),np.arange(100),np.arange(520,700),CFG['market'],'mse')
        a=select_ridge_pool(*args,y,*tail);changed=y.copy();changed[700:]=1e9;b=select_ridge_pool(*args,changed,*tail)
        np.testing.assert_array_equal(a[0],b[0]);self.assertEqual(a[1],b[1]);self.assertEqual(a[4],b[4])

    def test_ridge_oracle_contains_baseline(self):
        rng=np.random.default_rng(9);rr=rng.uniform(0,3,(4,100));state=rng.integers(0,3,size=rr.shape);y=rng.uniform(0,3,100);ix=np.arange(100);w=[.85,.05,.05,.05]
        losses=[evaluation_oracle(rr,d,state,y,ix,w,'Wh_mae')[0] for d in (np.zeros_like(rr),rng.normal(size=rr.shape))]
        self.assertLessEqual(min(losses),risk(rr,y,w,'Wh_mae')+1e-12)

    def test_regularization_scaling_is_sample_size_control(self):
        parts=np.array([[[.2,.3],[.2,.3]],[[.3,.2],[.1,.4]],[[.1,.4],[.3,.2]]]);counts=np.array([[4,2],[1,7]])
        center=np.array([.25,.5,.25]);cfg={'history_prior_count':64.};rho=np.array([.5,.5])
        a=old4.select_local(parts,rho,counts,center,cfg);b=old4.select_local(parts,rho,2*counts,center,{'history_prior_count':128.})
        np.testing.assert_array_equal(a,b)

    def test_same_contract_mixture_coherence(self):
        cfg={**CFG['offline'],'fit_episodes':160,'contract_episodes':40,'tune_episodes':40,'select_episodes':80,'test_episodes':40}
        from common import offline3
        data=offline3.generate_data(9915103,cfg,'null');ix=old4.reserve_indices(cfg);gen,disc,contracts,_=old4.fit_sources(data,cfg,ix,'common');contract=contracts['independent_reserve']
        trees=[old4.build_tree(gen,disc,contract,w,cfg)[0] for w in (np.array([1.,0,0]),np.array([0.,1,0]))]
        tree=mix_trees(trees,[.3,.7]);d=diagnose(tree)
        self.assertLess(max(d['max_coherence_error'],d['root_leaf_error']),3e-9)
        # Existing IPF uses 1e-11 projection tolerance; exact bit-level equality
        # is not its contract. Check the same 3e-9 bound as production.
        np.testing.assert_allclose(tree['p0'],contract['p0'],rtol=0,atol=3e-9)

    def test_cost_accounting_uses_actual_labels(self):
        self.assertEqual(required_labels('p0_only',512),0);self.assertEqual(required_labels('supervised_all',512),512)
        self.assertEqual(required_labels('supervised_fit',511),256);self.assertEqual(required_labels('sentinel_eb8',512),512)

    def test_holm_family_adjustment(self):
        np.testing.assert_allclose(holm([.01,.02,.04]),[.03,.04,.04])


if __name__=='__main__':unittest.main(verbosity=2)
