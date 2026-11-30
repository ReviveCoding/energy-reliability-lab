"""Information, certificate and timing tests, without touching final seeds."""
from __future__ import annotations
import copy, inspect, importlib.util, json, unittest
from pathlib import Path
from methods import (ROOT,BASE,v12,np,observed_features,weighted_tail,belief,choose,
                     baseline_assets,run_controller,candidate_decomposition)
_spec=importlib.util.spec_from_file_location('signal_v14_run',Path(__file__).with_name('run.py'))
_run=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_run)
load,protocol,source_files,sha,dump,OUT,now=(_run.load,_run.protocol,_run.source_files,_run.sha,_run.dump,_run.OUT,_run.now)


def toy_model(case,initial='probe32',inner='jump128'):
    model={'neighbors':32,'minimum_distinct_seeds':8,'cvar_alpha':.8,
           'seeds':list(range(16)),'features':{},'distance_limits':{'0':100.,'32':100.},
           'costs':{},'reference':{}}
    for n in (0,32):
        f=observed_features(v12.observable_state(case['states'][str(n)],n)); names=sorted(f)
        model['features'][str(n)]={'names':names,'mean':[f[k] for k in names],
             'scale':[1.]*len(names),'z':np.zeros((16,len(names))).tolist()}
    for delay in (0,24,96):
        model['costs'][str(delay)]={};model['reference'][str(delay)]={}
        for n,options,chosen in [(0,['stop','jump128','jump512','probe32'],initial),
                                  (32,['stop','jump128','jump512'],inner)]:
            row=[.5 if x==chosen else 1.1 for x in options]
            model['costs'][str(delay)][str(n)]={m:[row[:] for _ in range(16)] for m in ('expected','cvar')}
            model['reference'][str(delay)][str(n)]=[1.]*16
    return model


class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=protocol(); cls.case=load(BASE/'v10/signal/development/training_cases.json.gz')[0]
        cls.bundle,cls.selection,cls.frozen=baseline_assets()

    def run_case(self,case,model,delay=96,enabled=True,mode='expected'):
        provider=v12.PrefixProvider(case['states'],self.p['active_budgets'])
        path=run_controller(provider,model,self.p,delay,mode,self.bundle,self.selection,self.frozen,enabled)
        return path,provider.requests

    def test_exact_disabled_and_unsupported_fallback(self):
        for delay in self.p['delays']:
            expected=v12.run_controller(v12.PrefixProvider(self.case['states'],self.p['active_budgets']),
                        self.bundle,self.selection,self.frozen,self.p,delay)
            expected['delay']=delay
            for enabled in (False,True):
                model=toy_model(self.case);model['minimum_distinct_seeds']=100
                path,_=self.run_case(self.case,model,delay,enabled)
                path.pop('v14_diagnostics');path['delay']=delay
                self.assertEqual(path,expected)

    def test_privileged_risk_and_identity_poisoning(self):
        changed=copy.deepcopy(self.case);changed.update(seed=-999,operator='poison',scenario='poison',baseline_risk=-1e100)
        for state in changed['states'].values():
            state.update(risk=1e100,supervised_risk=-1e100,candidate_risks={k:999 for k in state['candidate_risks']})
        for mode in ('expected','cvar'):
            first,_=self.run_case(self.case,toy_model(self.case),mode=mode)
            second,_=self.run_case(changed,toy_model(self.case),mode=mode)
            self.assertEqual(first,second)

    def test_unrequested_future_prefix_poisoning(self):
        changed=copy.deepcopy(self.case);changed['states']['512']={'not_available':'poison'}
        first,requests=self.run_case(self.case,toy_model(self.case))
        second,other=self.run_case(changed,toy_model(self.case))
        self.assertEqual(requests,[0,32,128]);self.assertEqual(other,requests);self.assertEqual(first,second)
        stop=toy_model(self.case,initial='stop')
        changed['states']['32']=None;changed['states']['128']=None
        self.assertEqual(self.run_case(self.case,copy.deepcopy(stop)),self.run_case(changed,copy.deepcopy(stop)))

    def test_paid_requests_and_immutable_service_snapshots(self):
        for delay in self.p['delays']:
            path,requests=self.run_case(self.case,toy_model(self.case),delay)
            self.assertEqual(requests,[x['requested_labels'] for x in path['trace']])
            self.assertEqual(path['labels'],128);self.assertEqual(path['batches'],2)
            self.assertEqual(sum(x['end']-x['start'] for x in path['segments']),self.p['horizon'])
            for s in path['segments']:
                self.assertTrue(any(t['requested_labels']==s['snapshot_budget'] and t['elapsed']<=s['start'] for t in path['trace']))
            met=v12.evaluate_path(self.case,path,self.p)
            manual=sum((s['end']-s['start'])*self.case['states'][str(s['snapshot_budget'])]['risk']/self.p['horizon'] for s in path['segments'])+.1*128/1024
            self.assertAlmostEqual(met['objective'],manual,places=14)
            for t in path['trace']:
                self.assertEqual(t['forecast_sha256'],self.case['states'][str(t['requested_labels'])]['forecast_sha256'])

    def test_weighted_cvar_and_belief_are_finite(self):
        self.assertAlmostEqual(weighted_tail(np.array([0.,10.]),np.array([.9,.1]),.8),5.)
        obs=v12.observable_state(self.case['states']['0'],0);model=toy_model(self.case)
        ix,w,support=belief(obs,model)
        self.assertEqual(len(ix),16);self.assertAlmostEqual(w.sum(),1.);self.assertTrue(support['supported'])
        model['seeds']=[1]*16
        self.assertFalse(belief(obs,model)[2]['supported'])
        self.assertEqual(choose(obs,model,self.p,0,'expected')[0],'reference')

    def test_original_fit_audit_independence_and_fixed_candidates(self):
        from signal_v9 import prepare
        generation=copy.deepcopy(self.p);generation['budgets']=self.p['active_budgets']
        for op,sc,truth,current,law,p0,counts,unsup in v12.v10.make_episodes(self.p['seed_splits']['development'][0],generation):
            if sc!='same_events_law_shift':continue
            original=current[:128].copy();audit=original.copy();audit[1::2,1]=(audit[1::2,1]+1)%4
            _,_,pool,_=prepare(law,p0,counts,original,self.p['sentinel'],unsup)
            _,_,other,_=prepare(law,p0,counts,audit,self.p['sentinel'],unsup)
            self.assertTrue(all(np.array_equal(pool[k]['joint'],other[k]['joint']) for k in pool))
            fitting=original.copy();fitting[::2,1]=(fitting[::2,1]+1)%4
            _,_,other,_=prepare(law,p0,counts,fitting,self.p['sentinel'],unsup)
            self.assertTrue(all(np.array_equal(pool[k]['joint'],other[k]['joint']) for k in v12.v10.FIXED))
            self.assertTrue(any(not np.array_equal(pool[k]['joint'],other[k]['joint']) for k in pool if k not in v12.v10.FIXED))

    def test_candidate_value_decomposition(self):
        rows=candidate_decomposition([self.case])
        for row in rows:
            self.assertAlmostEqual(row['selection_gain']+row['certification_gain']+row['fitting_gain'],row['total_risk_gain'])
            if row['fixed_candidate']:self.assertAlmostEqual(row['fitting_gain'],0.)

    def test_prefix_whitelist_and_runtime_signature(self):
        for n in self.p['active_budgets']:
            self.assertEqual(set(v12.observable_state(self.case['states'][str(n)],n)),{'n','features','selected','adopted','forecast_sha256'})
        for f in (run_controller,choose,belief):
            self.assertFalse(set(inspect.signature(f).parameters)&{'case','risk','truth','scenario','world','future'})
        provider=v12.PrefixProvider(self.case['states'],self.p['active_budgets']);provider(0)
        with self.assertRaises(AssertionError):provider(0)
        with self.assertRaises(AssertionError):provider(2048)

    def test_seed_splits_are_disjoint_from_reused_training(self):
        groups=[set(s) for s in self.p['seed_splits'].values()]
        self.assertTrue(all(not a&b for i,a in enumerate(groups) for b in groups[:i]))
        reused=set()
        for name in self.p['reused_training_files']:reused.update(c['seed'] for c in load(BASE/name))
        self.assertFalse(set.union(*groups)&reused)
        self.assertEqual(len(v12.v10.CANDIDATES)-1,8)
        self.assertEqual(self.p['sentinel']['current_label_budgets'],[0,32,128,512,2048])


if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Contracts))
    dump(OUT/'TESTS.json',{'utc':now(),'passed':result.wasSuccessful(),'test_count':result.testsRun,
         'final_seeds_used':False,'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in source_files()}})
    raise SystemExit(0 if result.wasSuccessful() else 1)
