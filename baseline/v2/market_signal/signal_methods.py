from __future__ import annotations
import time
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from common import old, aggregates, paired


def soft_joint(prior, release, raw, lambda_prior, lambda_release, tolerance=1e-9):
    """Convex conditional-KL + two marginal-KL penalties, solved by convex dual.

    lambda_release='hard' fixes rows. A finite prior penalty explicitly
    relaxes coherence with the previously issued prior.
    """
    prior, release, raw = map(lambda v: np.asarray(v, float), (prior, release, raw))
    if raw.shape != (len(release), len(prior)) or np.any(raw<=0) or np.any(prior<=0) or np.any(release<=0):
        raise ValueError("positive compatible distributions required")
    if not np.allclose(raw.sum(1),1) or not np.isclose(prior.sum(),1) or not np.isclose(release.sum(),1):
        raise ValueError("normalized inputs required")
    if lambda_prior < 0 or (lambda_release != "hard" and lambda_release <= 0):
        raise ValueError("nonnegative prior and positive release penalties required")
    if lambda_prior == 0:
        J = release[:,None]*raw
        return J, {"dual_gradient_error":0.,"iterations":0,"success":True}
    lp, lr, lq = np.log(prior), np.log(release), np.log(raw)
    def objective(a_free):
        a = np.r_[a_free,0.]
        logits = lq+a
        logz = logsumexp(logits,axis=1)
        conditional = softmax(logits,axis=1)
        if lambda_release == "hard":
            r = release
            first = float(release @ logz)
        else:
            v = lr+logz/lambda_release
            r = softmax(v)
            first = float(lambda_release*logsumexp(v))
        cp = softmax(lp-a/lambda_prior)
        value = first + lambda_prior*logsumexp(lp-a/lambda_prior)
        grad = r @ conditional-cp
        return float(value), grad[:-1]
    result = minimize(objective,np.zeros(len(prior)-1),jac=True,method="L-BFGS-B",
        options={"ftol":1e-14,"gtol":tolerance*.1,"maxiter":600,"maxls":60})
    a = np.r_[result.x,0.]
    q = softmax(lq+a,axis=1)
    logz = logsumexp(lq+a,axis=1)
    r = release.copy() if lambda_release=="hard" else softmax(lr+logz/lambda_release)
    J = r[:,None]*q
    error = float(np.max(np.abs(J.sum(0)-softmax(lp-a/lambda_prior))))
    if not np.isfinite(result.fun) or error > max(2e-6,1000*tolerance):
        raise RuntimeError(f"soft convex solve failed: residual={error}, {result.message}")
    return J, {"dual_gradient_error":error,"iterations":int(result.nit),"success":bool(result.success)}


def interval_indices(cfg):
    a=cfg["train_episodes"]
    b=a+cfg["smoothing_selection_episodes"]
    c=b+cfg["calibration_fit_episodes"]
    d=c+cfg["calibration_selection_episodes"]
    e=d+cfg["test_episodes"]
    return {"train":np.arange(a),"smooth":np.arange(a,b),"calfit":np.arange(b,c),
            "calselect":np.arange(c,d),"test":np.arange(d,e)}


def fit_arrays(data,cfg,indices):
    g,y,e1,e2=data
    tr,dv=indices["train"],indices["smooth"]
    G,B,E=cfg["contexts"],cfg["target_bins"],cfg["release_events"]
    shapes={"p0":(G,B),"rho1":(G,E),"q1":(G,E,B),"rho2":(G,E,E),"q2":(G,E,E,B)}
    all_ix={"p0":(g,y),"rho1":(g,e1),"q1":(g,e1,y),"rho2":(g,e1,e2),"q2":(g,e1,e2,y)}
    dv_ix={"p0":(g[dv],),"rho1":(g[dv],),"q1":(g[dv],e1[dv]),
           "rho2":(g[dv],e1[dv]),"q2":(g[dv],e1[dv],e2[dv])}
    truths={"p0":y[dv],"rho1":e1[dv],"q1":y[dv],"rho2":e2[dv],"q2":y[dv]}
    arrays,settings,counts={},{},{}
    for name,shape in shapes.items():
        count=np.zeros(shape)
        np.add.at(count,tuple(z[tr] for z in all_ix[name]),1)
        counts[name]=count
        candidates={alpha:old.normalize_rows(count+alpha) for alpha in cfg["smoothing_candidates"]}
        alpha=min(candidates,key=lambda a:old.score_probabilities(candidates[a][dv_ix[name]],truths[name])["log_score"])
        arrays[name]=candidates[alpha]
        settings[name+"_smoothing"]=alpha
    joint_candidates={}
    for alpha in cfg["smoothing_candidates"]:
        joint=counts["q2"]+alpha
        joint/=joint.sum((1,2,3),keepdims=True)
        joint_candidates[alpha]=joint
    ja=min(joint_candidates,key=lambda a:old.score_probabilities(
        old.normalize_rows(joint_candidates[a])[g[dv],e1[dv],e2[dv]],y[dv])["log_score"])
    arrays["joint"]=joint_candidates[ja]
    settings["joint_smoothing"]=ja
    settings["raw_joint_final_conditional_max_difference"]=float(np.max(np.abs(
        old.normalize_rows(arrays["joint"])-arrays["q2"])))
    laws=[]
    for events in (e1,e2):
        count=np.zeros((G,B,E))
        np.add.at(count,(g[tr],y[tr],events[tr]),1)
        pooled=old.normalize_rows(count.sum(0)+1.)
        laws.append((count,pooled))
    gen_candidates={}
    for strength in cfg["generative_shrinkage_candidates"]:
        l1,l2=[old.normalize_rows(count+strength*pooled[None,:,:]) for count,pooled in laws]
        gen=arrays["p0"][:,None,None,:]*l1.transpose(0,2,1)[:,:,None,:]*l2.transpose(0,2,1)[:,None,:,:]
        gen_candidates[strength]=gen/gen.sum((1,2,3),keepdims=True)
    strength=min(gen_candidates,key=lambda s:old.score_probabilities(
        old.normalize_rows(gen_candidates[s])[g[dv],e1[dv],e2[dv]],y[dv])["log_score"])
    arrays["generative_joint"]=gen_candidates[strength]
    settings["generative_shrinkage"]=strength
    return arrays,settings


def corrupt_inputs(arrays,prior_bad,release_bad,cfg):
    out={key:val.copy() for key,val in arrays.items()}
    if prior_bad:
        wrong=np.full(cfg["target_bins"],.05/(cfg["target_bins"]-1))
        wrong[0]=.95
        w=cfg["bad_prior_mixing_weight"]
        out["p0"]=(1-w)*out["p0"]+w*wrong
    if release_bad:
        w=cfg["bad_release_law_mixing_weight"]
        for key in ("rho1","rho2"):
            out[key]=(1-w)*out[key]+w*out[key][...,::-1]
    return out


def calibrate_marginals(arrays,data,indices,cfg):
    """No scenario identifier or oracle truth enters this estimator."""
    g,y,e1,e2=data
    fit,select=indices["calfit"],indices["calselect"]
    out={key:val.copy() for key,val in arrays.items()}
    specs=[("p0",(g,y),(g[select],),y[select]),
           ("rho1",(g,e1),(g[select],),e1[select]),
           ("rho2",(g,e1,e2),(g[select],e1[select]),e2[select])]
    settings={}
    for name,ix,at,target in specs:
        counts=np.zeros_like(arrays[name])
        np.add.at(counts,tuple(v[fit] for v in ix),1)
        empirical=old.normalize_rows(counts+cfg["calibration_pseudocount"])
        choices={w:(1-w)*arrays[name]+w*empirical for w in cfg["calibration_blend_candidates"]}
        best=min(choices,key=lambda w:old.score_probabilities(choices[w][at],target)["log_score"])
        out[name]=choices[best]
        settings[name+"_historical_blend"]=best
    return out,settings


def tree_diagnostics(tree,reference=None):
    q0,q1,q2,r1,r2=[tree[k] for k in ("p0","q1","q2","rho1","rho2")]
    e1=np.einsum("ge,geb->gb",r1,q1)-q0
    e2=np.einsum("gej,gejb->geb",r2,q2)-q1
    normalization=max(float(np.max(np.abs(q.sum(-1)-1))) for q in (q0,q1,q2,r1,r2))
    diag={"issued_prior_coherence_error":float(max(np.abs(e1).max(),np.abs(e2).max())),
          "normalization_error":normalization,"minimum_probability":float(min(q.min() for q in (q0,q1,q2,r1,r2))),
          "own_joint_coherence_error":0.,"maximum_row_l1_shift":0.,"maximum_column_l1_shift":0.,
          "maximum_soft_dual_gradient_error":0.}
    if reference is not None:
        diag["before_issue_prior_l1_shift"]=float(np.max(np.abs(q0-reference["p0"]).sum(-1)))
        diag["reference_release_l1_shift"]=float(max(np.max(np.abs(r1-reference["rho1"]).sum(-1)),
                                                    np.max(np.abs(r2-reference["rho2"]).sum(-1))))
    else:
        diag["before_issue_prior_l1_shift"]=0.
        diag["reference_release_l1_shift"]=0.
    return diag


def tree_from_joint(joint):
    tree={"p0":joint.sum((1,2)),"q1":old.normalize_rows(joint.sum(2)),
          "q2":old.normalize_rows(joint),"rho1":joint.sum((2,3)),
          "rho2":old.normalize_rows(joint.sum(3))}
    tree["diagnostics"]=tree_diagnostics(tree)
    tree["diagnostics"]["own_joint_coherence_error"]=tree["diagnostics"]["issued_prior_coherence_error"]
    return tree


def raw_tree(arrays):
    tree={k:arrays[k].copy() for k in ("p0","q1","q2","rho1","rho2")}
    tree["diagnostics"]=tree_diagnostics(tree)
    return tree


def reconcile_tree(arrays,cfg,lambda_prior=None,lambda_release=None):
    hard=lambda_prior is None
    tree={k:arrays[k].copy() for k in ("p0","q1","q2","rho1","rho2")}
    ownerr,rowshift,colshift,dualerr=0.,0.,0.,0.
    max_iterations=0
    def solve(parent,release,raw):
        nonlocal ownerr,rowshift,colshift,dualerr,max_iterations
        if hard:
            children,err,iteration=old.kl_project(parent,release,raw,
                cfg["projection_tolerance"],cfg["projection_max_iterations"])
            newrelease=release
            col=parent
            max_iterations=max(max_iterations,iteration)
            ownerr=max(ownerr,err)
        else:
            J,diag=soft_joint(parent,release,raw,lambda_prior,lambda_release,cfg["soft_optimizer_tolerance"])
            newrelease=J.sum(1)
            col=J.sum(0)
            children=J/newrelease[:,None]
            ownerr=max(ownerr,float(np.max(np.abs(newrelease@children-col))))
            dualerr=max(dualerr,diag["dual_gradient_error"])
            max_iterations=max(max_iterations,diag["iterations"])
        rowshift=max(rowshift,float(np.abs(newrelease-release).sum()))
        colshift=max(colshift,float(np.abs(col-parent).sum()))
        return children,newrelease
    for g in range(len(arrays["p0"])):
        tree["q1"][g],tree["rho1"][g]=solve(arrays["p0"][g],arrays["rho1"][g],arrays["q1"][g])
        for e in range(tree["q1"].shape[1]):
            tree["q2"][g,e],tree["rho2"][g,e]=solve(tree["q1"][g,e],arrays["rho2"][g,e],arrays["q2"][g,e])
    diag=tree_diagnostics(tree)
    diag.update(own_joint_coherence_error=ownerr,maximum_row_l1_shift=rowshift,
                maximum_column_l1_shift=colshift,maximum_soft_dual_gradient_error=dualerr,
                maximum_solver_iterations=max_iterations)
    tree["diagnostics"]=diag
    return tree


def score_tree(tree,data,idx):
    g,y,e1,e2=[v[idx] for v in data]
    scores=old.score_probabilities(tree["q2"][g,e1,e2],y)
    scores["stage1_log_score"]=old.score_probabilities(tree["q1"][g,e1],y)["log_score"]
    scores["prior_log_score"]=old.score_probabilities(tree["p0"][g],y)["log_score"]
    scores["event_log_score"]=.5*(old.score_probabilities(tree["rho1"][g],e1)["log_score"]+
                                  old.score_probabilities(tree["rho2"][g,e1],e2)["log_score"])
    return scores


def select_soft(arrays,data,indices,cfg):
    base=raw_tree(arrays)
    base_event=score_tree(base,data,indices["calselect"])["event_log_score"]
    options=[]
    cache={}
    for lambda_prior in cfg["lambda_prior_candidates"]:
        for lambda_release in cfg["lambda_release_candidates"]:
            if lambda_prior==0 and cache:
                tree=cache[(0.,cfg["lambda_release_candidates"][0])]
            else:
                tree=reconcile_tree(arrays,cfg,lambda_prior,lambda_release)
            cache[(lambda_prior,lambda_release)]=tree
            score=score_tree(tree,data,indices["calselect"])
            feasible=score["event_log_score"]<=base_event+cfg["event_score_tolerance_nats"]+1e-12
            options.append({"lambda_prior":lambda_prior,"lambda_release":lambda_release,
                            "log_score":score["log_score"],"event_log_score":score["event_log_score"],
                            "event_score_feasible":bool(feasible)})
    accepted=[x for x in options if x["event_score_feasible"]]
    best=min(accepted,key=lambda x:x["log_score"])
    best_prior=min([x for x in accepted if x["lambda_release"]=="hard"],key=lambda x:x["log_score"])
    fixed=cache[(1.,1.)]
    return (cache[(best["lambda_prior"],best["lambda_release"])],
            cache[(best_prior["lambda_prior"],best_prior["lambda_release"])],fixed,
            {"selected_two_trust":best,"selected_prior_only":best_prior,
             "baseline_event_log_score":base_event,"grid":options})


def run_signal(cfg,seeds,seed_offset):
    rows,decisions=[],[]
    indices=interval_indices(cfg)
    generation=dict(cfg,development_episodes=cfg["smoothing_selection_episodes"]+
        cfg["calibration_fit_episodes"]+cfg["calibration_selection_episodes"])
    scenarios=(("matched",False,False),("wrong_prior",True,False),
               ("wrong_release",False,True),("both_wrong",True,True))
    for seed in seeds:
        started=time.perf_counter()
        data=old.synthetic_signal(seed+seed_offset,generation)
        arrays,fit_settings=fit_arrays(data,cfg,indices)
        joint=tree_from_joint(arrays["joint"])
        generative=tree_from_joint(arrays["generative_joint"])
        assert fit_settings["raw_joint_final_conditional_max_difference"]<1e-12
        for scenario,pbad,rbad in scenarios:
            supplied=corrupt_inputs(arrays,pbad,rbad,cfg)
            calibrated,calibration_settings=calibrate_marginals(supplied,data,indices,cfg)
            soft,prior_only,fixed,soft_settings=select_soft(supplied,data,indices,cfg)
            csoft,_,cfixed,csoft_settings=select_soft(calibrated,data,indices,cfg)
            methods={"raw_equal_grid":raw_tree(supplied),"joint_equal_grid":joint,
                     "coherent_generative":generative,"hard_supplied":reconcile_tree(supplied,cfg),
                     "hard_calibrated_before_issue":reconcile_tree(calibrated,cfg),
                     "soft_supplied_prior_only":prior_only,"soft_supplied_two_trust":soft,
                     "soft_supplied_fixed_trust":fixed,"soft_calibrated_two_trust":csoft,
                     "soft_calibrated_fixed_trust":cfixed}
            for method,tree in methods.items():
                scores=score_tree(tree,data,indices["test"])
                diag=dict(tree["diagnostics"])
                ref=tree_diagnostics(tree,supplied)
                diag["before_issue_prior_l1_shift"]=ref["before_issue_prior_l1_shift"]
                diag["reference_release_l1_shift"]=ref["reference_release_l1_shift"]
                # This is the gap under the original supplied release law, distinct from own rows.
                supplied_gap1=np.einsum("ge,geb->gb",supplied["rho1"],tree["q1"])-tree["p0"]
                supplied_gap2=np.einsum("gej,gejb->geb",supplied["rho2"],tree["q2"])-tree["q1"]
                diag["supplied_release_coherence_error"]=float(max(np.abs(supplied_gap1).max(),np.abs(supplied_gap2).max()))
                if method.startswith("soft_calibrated"):
                    setting=csoft_settings["selected_two_trust"] if "two_trust" in method else {"lambda_prior":1.,"lambda_release":1.}
                elif method.startswith("soft_supplied"):
                    setting=soft_settings["selected_prior_only" if "prior_only" in method else "selected_two_trust"] if "fixed" not in method else {"lambda_prior":1.,"lambda_release":1.}
                else:
                    setting={"lambda_prior":"not_applicable","lambda_release":"not_applicable"}
                assert diag["minimum_probability"]>0
                assert diag["normalization_error"]<1e-10
                rows.append({"dataset":"new_synthetic_release_episodes","seed":seed,"scenario":scenario,"method":method,
                    "lambda_prior":setting["lambda_prior"],"lambda_release":setting["lambda_release"],
                    **scores,**diag})
            decisions.append({"seed":seed,"scenario":scenario,"fitting":fit_settings,
                "calibration":calibration_settings,"soft_supplied_selection":soft_settings,
                "soft_calibrated_selection":csoft_settings})
            print(f"signal v2 seed={seed} scenario={scenario} complete",flush=True)
        print(f"signal v2 seed={seed} all conditions complete in {time.perf_counter()-started:.2f}s",flush=True)
    metrics=["log_score","brier","ordered_crps","stage1_log_score","prior_log_score","event_log_score",
        "issued_prior_coherence_error","own_joint_coherence_error","supplied_release_coherence_error",
        "before_issue_prior_l1_shift","maximum_row_l1_shift","maximum_column_l1_shift",
        "maximum_soft_dual_gradient_error","normalization_error","minimum_probability"]
    return {"rows":rows,"aggregate":aggregates(rows,["scenario","method"],metrics),
            "paired":paired(rows,["scenario"],["raw_equal_grid","hard_calibrated_before_issue","coherent_generative",
                  "soft_supplied_prior_only","soft_supplied_fixed_trust"],metrics),"decisions":decisions,
            "metadata":{"split_sizes":{key:len(v) for key,v in indices.items()},
               "historical_calibration_timing":"completed independent episodes; no current test target/event used",
               "corruption_scope":"persistent and visible in historical predictions; no scenario flag or oracle in estimator",
               "generative_assumption":"two events conditionally independent given context and target, matching this simulator",
               "soft_contract":"finite marginal penalties relax original issued-prior coherence; repaired joint mass is normalized",
               "reference_status":"joint and raw have identical final conditionals after equal smoothing tuning",
               "synthetic_seed_offset":seed_offset}}
