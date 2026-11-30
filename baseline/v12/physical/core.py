"""Pre-audit focused testing with the frozen fixed-menu Gaussian contract."""
from dataclasses import replace
import importlib.util,sys
from pathlib import Path
import numpy as np
from scipy.stats import t
LAB=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('physical_v11_frozen_v12',LAB/'v11/physical/core.py')
old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
v5,ref,legacy=old.v5,old.ref,old.legacy
fit_models,frozen_physics=old.fit_models,old.frozen_physics
concatenate_banks,candidate_family,cost=old.concatenate_banks,old.candidate_family,old.cost
make_plan,decide,deploy=old.make_plan,old.decide,old.deploy
gaussian_noise,contract_valid=old.gaussian_noise,old.contract_valid
audit_statistics=old.old.audit_statistics
immutable=old.old.immutable

def focus_plan(plan,strategy):
    """Use the original counts/menu. No audit outcome or hidden truth is input.

    singleton: one predeclared full-target gray7 candidate, alpha .025.
    weighted: four candidates, Bonferroni alpha weights .1/.7/.1/.1.
    Both are exact t marginal bounds under the inherited Gaussian contract.
    """
    if len(plan.names)!=4:raise ValueError('Four locked candidates are required')
    if strategy=='singleton':
        ix=np.array([1]);directions=plan.directions[:,ix]
        critical=float(t.ppf(1-plan.alpha,plan.df))
        names=(plan.names[1],)
        covariance=plan.covariance_unit[np.ix_(ix,ix)]
    elif strategy=='weighted':
        allocation=np.array([.1,.7,.1,.1]);assert np.isclose(allocation.sum(),1.,atol=1e-15)
        directions=plan.directions;names=plan.names;covariance=plan.covariance_unit
        critical=immutable(t.ppf(1-plan.alpha*allocation,plan.df))
    else:raise ValueError(strategy)
    return replace(plan,directions=immutable(directions),names=names,critical=critical,
        covariance_unit=immutable(covariance),numerical_alpha=0.,quantile_draws=0,
        order_index=0,numerical_failure_bound=0.)
