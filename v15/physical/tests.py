"""Observable-router, physical, audit, seed and one-use-final contracts."""
from __future__ import annotations
import select
import sys
sys.dont_write_bytecode = True
import copy
import inspect
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from scipy.stats import t
import run
methods = run.methods


def toy(settings):
    features, losses, seeds = [], [], []
    for seed in settings["development_seeds"]:
        for temperature in (20.,40.):
            for repeat in range(4):
                features.append([temperature,.002*repeat,.0001*repeat])
                losses.append([1.+(.2 if temperature==40. else -.2)*(1-w) for w in settings["weights"]])
                seeds.append(seed)
    return np.array(features),np.array(losses),np.array(seeds)


def leaves(tree):
    if tree["kind"] == "leaf": return [tree]
    return leaves(tree["left"])+leaves(tree["right"])


class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = run.config()
        cls.x,cls.y,cls.s = toy(cls.cfg["learner"])
        cls.model = methods.fit_router(cls.x,cls.y,cls.s,cls.cfg["learner"],"safe_depth2")
        cls.seed = cls.cfg["debug_seeds"][0]
        cls.fits = run.fit_seed(cls.cfg,cls.seed)

    def test_actual_observable_partition_minimizes_routed_loss(self):
        weights = np.array([methods.route(self.model,x)["weight"] for x in self.x])
        np.testing.assert_array_equal(weights[self.x[:,0]==20.],0.)
        np.testing.assert_array_equal(weights[self.x[:,0]==40.],1.)
        chosen = np.array([self.cfg["weights"].index(w) for w in weights])
        self.assertAlmostEqual(self.y[np.arange(len(self.y)),chosen].mean(),.9)
        self.assertLess(self.y[np.arange(len(self.y)),chosen].mean(),self.y[:,-1].mean())

    def test_exact_endpoint_is_not_diluted_by_other_leaves(self):
        result = methods.route(self.model,np.array([40.,.004,.0002]))
        self.assertEqual(result["weight"],1.)
        self.assertEqual(result["reason"],"gray7_leaf")
        self.assertNotIn("probabilities",result)

    def test_confidence_guard_rejects_unconvincing_shrinkage(self):
        losses = np.ones_like(self.y)
        for i,seed in enumerate(self.cfg["development_seeds"]):
            losses[self.s==seed,:-1] += -.01 if i<6 else .02
        model = methods.fit_router(self.x,losses,self.s,self.cfg["learner"],"safe_depth2")
        self.assertTrue(all(methods.route(model,x)["weight"]==1. for x in self.x))

    def test_exact_gray7_on_numerical_ties(self):
        model = methods.fit_router(self.x,np.ones_like(self.y),self.s,self.cfg["learner"],"point_depth2")
        self.assertEqual(model["tree"]["weight"],1.)

    def test_seed_holdout_removes_all_rows_of_that_seed(self):
        self.assertEqual(len(self.model["leave_one_seed_trees"]),12)
        for seed,tree in self.model["leave_one_seed_trees"].items():
            for leaf in leaves(tree):
                self.assertNotIn(int(seed),leaf["training_seeds"])
                self.assertGreaterEqual(len(leaf["training_seeds"]),8)

    def test_stability_fallback_is_exact(self):
        model = copy.deepcopy(self.model)
        first = next(iter(model["leave_one_seed_trees"].values()))
        methods.leaf_for(first,self.x[0])["weight"] = 1.
        result = methods.route(model,self.x[0])
        self.assertEqual(result["weight"],1.)
        self.assertEqual(result["reason"],"leave_one_seed_instability")

    def test_invalid_and_unsupported_observations_use_gray7(self):
        for features in ([float('nan'),0.,0.],[1.,2.],[10000.,0.,0.]):
            self.assertEqual(methods.route(self.model,features)["weight"],1.)

    def test_determinism_and_router_immutability(self):
        rebuilt = methods.fit_router(self.x,self.y,self.s,self.cfg["learner"],"safe_depth2")
        self.assertEqual(methods.digest(self.model),methods.digest(rebuilt))
        before = methods.digest(self.model)
        for x in self.x: methods.route(self.model,x)
        self.assertEqual(before,methods.digest(self.model))

    def test_api_excludes_latent_labels_and_audit_truth(self):
        self.assertEqual(set(inspect.signature(methods.fit_router).parameters),{"features","losses","seeds","settings","variant"})
        self.assertEqual(set(inspect.signature(methods.route).parameters),{"model","features"})
        self.assertEqual(set(inspect.signature(methods.observed_features).parameters),{"bank","fitted_gray7"})
        self.assertEqual(set(inspect.signature(methods.singleton_path_plan).parameters),{"original_plan","path_predictions","name"})

    def test_foreign_and_missing_training_seeds_are_rejected(self):
        for ids in (self.s+1,np.where(self.s==self.s[0],self.s[-1],self.s)):
            with self.assertRaises(ValueError): methods.fit_router(self.x,self.y,ids,self.cfg["learner"],"safe_depth1")

    def test_all_allowed_paths_preserve_vertices_and_exact_anchors(self):
        core = methods.baseline; r = self.fits[0]
        a,lo,hi = core.v5.vertex_constraints(self.cfg["gray_box"])
        bank = core.ref.make_bank(run.rng(self.cfg,self.seed,40000),1024)
        for weight in np.linspace(0,1,21):
            model = methods.complexity_path(r["fits"][108]["gray4"],r["fits"][108]["gray7"],weight,self.cfg["gray_box"])
            self.assertGreaterEqual(np.min(a@model.coefficients-lo),-1e-8)
            self.assertGreaterEqual(np.min(hi-a@model.coefficients),-1e-8)
            metric = core.v5.evaluate(model,bank,1.,False,r["ns"])
            self.assertEqual(metric["anchor_max_change_kwh"],0.)
            self.assertEqual(metric["increment_violation_rate"],0.)
        self.assertIs(methods.complexity_path(r["fits"][108]["gray4"],r["fits"][108]["gray7"],1.,self.cfg["gray_box"]),r["fits"][108]["gray7"])

    def test_original_singleton_counts_critical_and_exact_fallback(self):
        core = methods.baseline; r = self.fits[0]
        reference = core.v5.predict(r["frozen"],r["audit_bank"],r["ns"])
        for n,total,algorithm,df in ((108,36,"joint_t",24),(72,72,"block_t",5)):
            family,names = core.candidate_family(r["fits"][n],r["fits"][36],"test")
            pred = np.column_stack([core.v5.predict(m,r["audit_bank"],r["ns"]) for m in family])
            original = core.make_plan(reference,pred,names,algorithm,run.rng(self.cfg,self.seed,100),total=total,simulations=4096)
            exact = core.focus_plan(original,"singleton")
            path = methods.singleton_path_plan(original,pred[:,1],"v15_gray7_fallback")
            np.testing.assert_array_equal(path.counts,original.counts)
            self.assertEqual(path.df,df)
            self.assertEqual(path.critical,t.ppf(.975,df))
            self.assertEqual(core.cost(0,n,total)["n_observed_pairs"],144)
            observations = run.rng(self.cfg,self.seed,300).normal(.03,.04,(12,36))
            a,b = core.decide(exact,observations),core.decide(path,observations)
            for key in ("moment","standard_error","upper","candidate_lambda"):
                np.testing.assert_array_equal(a[key],b[key])
            self.assertEqual(a["deployed_lambda"],b["deployed_lambda"])

    def test_unpurchased_audit_response_poison_invariance(self):
        core = methods.baseline; r = self.fits[0]
        reference = core.v5.predict(r["frozen"],r["audit_bank"],r["ns"])
        family,names = core.candidate_family(r["fits"][108],r["fits"][36],"test")
        pred = np.column_stack([core.v5.predict(m,r["audit_bank"],r["ns"]) for m in family])
        old = core.make_plan(reference,pred,names,"joint_t",run.rng(self.cfg,self.seed,100),total=36,simulations=4096)
        plan = methods.singleton_path_plan(old,.5*pred[:,0]+.5*pred[:,1],"test")
        obs = run.rng(self.cfg,self.seed,300).normal(.03,.04,(12,36)); poison=obs.copy()
        for i,count in enumerate(plan.counts): poison[i,count:]=np.nan
        for key in ("moment","standard_error","upper","candidate_lambda"):
            np.testing.assert_array_equal(core.decide(plan,obs)[key],core.decide(plan,poison)[key])

    def test_teacher_saved_postaudit_loss_and_distinct_streams(self):
        seen=[]; original=run.rng
        def track(cfg,seed,stream): seen.append(stream); return original(cfg,seed,stream)
        with tempfile.TemporaryDirectory() as tmp,patch.object(run,"rng",side_effect=track):
            rows=run.teacher_records(self.cfg,self.seed,self.fits[:1],Path(tmp))
            data=np.load(Path(tmp)/("seed_%d.npz"%self.seed))
            for row in rows:
                key=row["key"];a,b,ref,y=[data[key+"_"+name] for name in ("gray4","gray7","reference","truth")]
                expected=[]
                for i,w in enumerate(self.cfg["weights"]):
                    deployed=ref[None,:]+data[key+"_lambdas"][i,:,None]*((1-w)*a+w*b-ref)[None,:]
                    expected.append(np.abs(deployed-y[None,:]).mean())
                np.testing.assert_allclose(expected,json.loads(row["losses_json"]),atol=1e-14)
        self.assertIn(39000,seen)
        self.assertTrue(any(35000<=s<36000 for s in seen))
        self.assertFalse(any(30000<=s<31000 or s==40000 for s in seen))

    def test_v14_historical_registry_and_primitive_are_unchanged(self):
        registry=run.legacy_registry(); r=self.fits[0]
        f=methods.observed_features(r["bank"],r["fits"][108]["gray7"])
        before=methods.digest(registry)
        for name in ("cellwise_observed","stability","hierarchical","safe"):
            result=methods.legacy.route(registry,"iid",f,name)
            self.assertIn(result["choice"],(None,0,1,2,3))
        self.assertEqual(methods.digest(registry),before)
        self.assertEqual(registry["development_seeds"][0],17200103)
        self.assertEqual(methods.complexity_path,methods.legacy.complexity_path)

    def test_registered_namespaces_and_raw_rng_streams_are_distinct(self):
        all_new=json.loads((run.ROOT/"config/v15_seed_registry.json").read_text())
        all_old=json.loads((run.ROOT/"config/v14_seed_registry.json").read_text())
        values=[s for r in all_new.values() for k,v in r.items() if isinstance(v,list) for s in v]
        old={s for r in all_old.values() for k,v in r.items() if isinstance(v,list) for s in v}
        self.assertEqual(len(values),len(set(values)));self.assertFalse(set(values)&old)
        streams=[10,14,20,21,30,10000,30000,35000,39000,40000]
        draws=[run.rng(self.cfg,self.seed,s).bytes(32) for s in streams]
        self.assertEqual(len(draws),len(set(draws)))

    def test_original_noise_contract_scope(self):
        core=methods.baseline
        self.assertTrue(core.contract_valid("block_t","gaussian_correlated"))
        self.assertTrue(core.contract_valid("block_t","gaussian_heteroscedastic"))
        self.assertFalse(core.contract_valid("joint_t","gaussian_correlated"))
        self.assertFalse(core.contract_valid("block_t","student_t4_stress"))

    def test_exclusive_final_refuses_missing_review_and_repeat(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(run,"OUT",Path(tmp)),patch.object(run,"validate_lock") as validator:
            with self.assertRaisesRegex(RuntimeError,"readiness"):run.start_final(self.cfg,False)
            (Path(tmp)/"final_run_started.json").write_text('{}')
            with self.assertRaisesRegex(RuntimeError,"already started"):run.start_final(self.cfg,True)
            validator.assert_not_called()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"receipt.json";run.write_json(path,{"attempt":1},exclusive=True)
            with self.assertRaises(FileExistsError):run.write_json(path,{"attempt":2},exclusive=True)


if __name__ == "__main__":
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Contracts))
    run.write_json(run.OUT/"tests.json",dict(passed=result.wasSuccessful(),test_count=result.testsRun,
        failures=len(result.failures),errors=len(result.errors),final_seeds_used=False,
        contract_seed=run.config()["debug_seeds"][0],utc=run.utc(),source_sha256=run.manifest(run.source_paths())))
    raise SystemExit(0 if result.wasSuccessful() else 1)
