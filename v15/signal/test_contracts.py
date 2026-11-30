"""Information, certificate and timing tests, without touching final seeds."""
from __future__ import annotations
import copy, inspect, importlib.util, json, unittest
from pathlib import Path
from methods import (ROOT,BASE,v12,np,observed_features,weighted_tail,belief,choose,
                     baseline_assets,run_controller,candidate_decomposition,head_features,component_belief,cluster_standard_error,path_components,run_frozen_v14,frozen_v14_assets)
_spec=importlib.util.spec_from_file_location('signal_v15_run',Path(__file__).with_name('run.py'))
_run=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_run)
load,protocol,source_files,sha,dump,OUT,now=(_run.load,_run.protocol,_run.source_files,_run.sha,_run.dump,_run.OUT,_run.now)


def toy_model(case,initial='probe32',inner='jump128'):
    model={'neighbors':32,'minimum_distinct_seeds':8,'cvar_alpha':.8,
           'seeds':list(range(16)),'features':{},'distance_limits':{'0':100.,'32':100.},
           'head_features':{},'head_distance_limits':{},'components':{}}
    for head in ('information','learning','total'):
        model['head_features'][head]={};model['head_distance_limits'][head]={'0':100.,'32':100.}
        for n in (0,32):
            f=head_features(v12.observable_state(case['states'][str(n)],n),head); names=sorted(f)
            model['head_features'][head][str(n)]={'names':names,'mean':[f[k] for k in names],
                 'scale':[1.]*len(names),'z':np.zeros((16,len(names))).tolist()}
    model['features']=copy.deepcopy(model['head_features']['total'])
    for delay in (0,24,96):
        model['components'][str(delay)]={}
        for n,options,chosen in [(0,['stop','jump128','jump512','probe32'],initial),
                                  (32,['stop','jump128','jump512'],inner)]:
            row=[[-.5 if x==chosen else .1,0.,0.,0.] for x in options]
            model['components'][str(delay)][str(n)]={m:[copy.deepcopy(row) for _ in range(16)] for m in ('split_mean','split_guard')}
    return model


class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=protocol(); cls.case=load(BASE/'v10/signal/development/training_cases.json.gz')[0]
        cls.bundle,cls.selection,cls.frozen=baseline_assets()

    def run_case(self,case,model,delay=96,enabled=True,mode='split_mean'):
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
        for mode in ('split_mean','split_guard'):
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
        self.assertEqual(choose(obs,model,self.p,0,'split_mean')[0],'reference')

    def test_original_fit_audit_independence_and_fixed_candidates(self):
        from signal_v9 import prepare
        generation=_run.generation_protocol(self.p,'debug')
        for op,sc,truth,current,law,p0,counts,unsup in v12.v10.make_episodes(self.p['debug_seed'],generation):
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

    def test_four_components_reconstruct_every_path_difference(self):
        for delay in self.p['delays']:
            for n,plans in [(0,['stop','jump128','jump512','forced32_jump128']), (32,['forced32_stop','forced32_jump128','forced32_jump512'])]:
                reference=v12.case_path(self.case,'stop' if n==0 else 'forced32_stop',self.frozen,self.p,delay)
                base=path_components(self.case,reference,n,self.p)
                for name in plans:
                    path=v12.case_path(self.case,name,self.frozen,self.p,delay)
                    delta=path_components(self.case,path,n,self.p)-base
                    exact=v12.evaluate_path(self.case,path,self.p)['objective']-v12.evaluate_path(self.case,reference,self.p)['objective']
                    self.assertAlmostEqual(float(delta.sum()),exact,places=13)

    def test_cluster_error_uses_distinct_seeds(self):
        self.assertEqual(cluster_standard_error(np.array([1.,2.,3.]),np.ones(3)/3,np.array([1,1,1])),0.)
        self.assertGreater(cluster_standard_error(np.array([1.,3.]),np.ones(2)/2,np.array([1,2])),0.)
        model=toy_model(self.case);obs=v12.observable_state(self.case['states']['0'],0)
        model['seeds']=[1]*16
        self.assertFalse(component_belief(obs,model,'learning')[2]['supported'])

    def test_frozen_v14_bytes_and_controller_are_preserved(self):
        root=Path(__file__).resolve().parent/'frozen_v14';prior=load(ROOT/'config/v15_prior_evidence_snapshot.json')['files']
        for name in ('model.json.gz','selection.json'):
            self.assertEqual(sha(root/name),prior['artifacts/v14/signal/'+name]['sha256'])
        assets=frozen_v14_assets()
        for delay in self.p['delays']:
            provider=v12.PrefixProvider(self.case['states'],self.p['active_budgets'])
            path=run_frozen_v14(provider,self.p,delay,self.bundle,self.selection,self.frozen,assets)
            self.assertEqual(provider.requests,[step['requested_labels'] for step in path['trace']])
            self.assertEqual(path['labels'],provider.requests[-1])

    def test_effective_rng_streams_are_phase_disjoint(self):
        streams={}
        for phase,seeds in self.p['seed_splits'].items():
            offset=_run.generation_protocol(self.p,phase)['offset'];values=set()
            law_n=self.p['sentinel']['historical_per_class'][0]
            for seed in seeds:
                for op in (0,1):
                    values.add(offset+seed+op*100000+law_n)
                    values.add(offset+seed+op*100000+910003)
                    for code in (0,1):
                        base=offset+seed+op*1000000+law_n*20+code*30000000
                        values.update([base+111,base+333])
            streams[phase]=values
        self.assertTrue(all(not streams[a]&streams[b] for i,a in enumerate(streams) for b in list(streams)[:i]))
        self.assertEqual(len({self.p['phase_rng_offsets'][p] for p in ('debug','development','selection','final')}),4)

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
