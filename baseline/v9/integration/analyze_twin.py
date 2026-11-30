"""Post-evaluation descriptive integration; never changes frozen predictions."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

V9=Path(__file__).resolve().parents[1]
ROOT=V9/'twinresolve'


def main():
    d=pd.read_csv(ROOT/'results/per_seed.csv',keep_default_na=False)
    out=ROOT/'review';out.mkdir(exist_ok=True)
    metric='mean_interval_score'
    refs=['gradient_gaussian','fixed_support','dormplus_none','dormplus_recent']
    candidates=['plugin_prior_score','plugin_conditional_score','plugin_adaptive_bias_score',
                'plugin_local_score','plugin_quantile_unrestricted',
                'oracle_prior_score','oracle_conditional_score','oracle_quantile_unrestricted']
    rows=[]
    for (track,condition,scenario),g in d.groupby(['track','condition','scenario']):
        for cand in candidates:
            a=g[g.method.eq(cand)].set_index('seed')[metric].sort_index()
            if len(a)==0:continue
            for ref in refs:
                b=g[g.method.eq(ref)].set_index('seed')[metric].sort_index()
                assert a.index.equals(b.index)
                delta=a-b
                rows.append(dict(track=track,condition=condition,scenario=scenario,
                    candidate=cand,reference=ref,n_seeds=len(a),candidate_mean=float(a.mean()),
                    reference_mean=float(b.mean()),difference=float(delta.mean()),
                    relative_change_percent=float(100*delta.mean()/b.mean()),
                    wins=int((delta<-1e-12).sum()),losses=int((delta>1e-12).sum()),
                    ties=int((abs(delta)<=1e-12).sum()),scope='exploratory descriptive; no confirmatory p-value'))
    pd.DataFrame(rows).to_csv(out/'descriptive_condition_comparisons.csv',index=False)
    info=pd.read_csv(ROOT/'results/information_value.csv')
    pivot=info.pivot(index=['seed','condition','rho','scenario'],columns='method',values='conditional_expected_score')
    diagnostic=pd.DataFrame(index=pivot.index)
    diagnostic['future_information_gain_within_shared_hull']=pivot['oracle_prior_score']-pivot['oracle_conditional_score']
    diagnostic['remaining_hull_restriction_gap']=pivot['oracle_conditional_score']-pivot['oracle_quantile_unrestricted']
    diagnostic['gaussian_to_oracle_hull_gap']=pivot['gradient_gaussian']-pivot['oracle_conditional_score']
    diagnostic.reset_index().to_csv(out/'oracle_expected_risk_decomposition.csv',index=False)
    assert diagnostic.min().min()>-1e-8
    assert abs(diagnostic.reset_index().query('rho==0').future_information_gain_within_shared_hull).max()<1e-12
    macro=d.groupby(['track','method'])[[metric,'coverage','mean_width']].mean().reset_index()
    macro.to_csv(out/'method_macro.csv',index=False)
    phase=pd.read_csv(ROOT/'results/phase_per_seed.csv',keep_default_na=False)
    phase.groupby(['track','condition','scenario','phase','method'])[[metric,'coverage','mean_width']].mean().reset_index().to_csv(out/'phase_descriptive.csv',index=False)
    late=[]
    clean=phase[(phase.scenario=='independent')&(phase.phase==1)]
    for (track,condition),g in clean.groupby(['track','condition']):
        for candidate in ['plugin_adaptive_bias_score','plugin_local_score']:
            a=g[g.method==candidate].set_index('seed')[metric].sort_index()
            b=g[g.method=='gradient_gaussian'].set_index('seed')[metric].sort_index()
            delta=a-b
            late.append(dict(track=track,condition=condition,candidate=candidate,
                reference='gradient_gaussian',candidate_mean=float(a.mean()),reference_mean=float(b.mean()),
                relative_change_percent=float(100*delta.mean()/b.mean()),
                wins=int((delta<-1e-12).sum()),losses=int((delta>1e-12).sum()),
                scope='post-hoc descriptive second-half no-bias-shift sensitivity; not a new confirmatory test'))
    pd.DataFrame(late).to_csv(out/'cold_start_sensitivity.csv',index=False)
    fit=pd.read_csv(ROOT/'results/distribution_fits.csv',keep_default_na=False)
    fit=fit.rename(columns={'rho':'estimated_rho'})
    fit['dgp_rho']=fit['condition'].map(lambda s:float(s.removeprefix('rho_')) if s.startswith('rho_') else np.nan)
    fit.to_csv(out/'distribution_fits_explicit_schema.csv',index=False)
    summary={
        'descriptive_comparisons':len(rows),
        'risk_decomposition_rows':len(diagnostic),
        'risk_decomposition_numerical_inequalities_checked':True,
        'iid_no_information_identity_checked':True,
        'fit_success_execution_rows':int(fit.fit_success.astype(str).str.lower().eq('true').sum()),
        'fit_execution_rows':len(fit),
        'fit_rows_are_not_independent_training_datasets':True,
        'all_outputs_post_evaluation_descriptive':True,
        'unrestricted_methods_different_action_class':True,
        'external_seed_variation':'release noise conditional on fixed observed targets and fitted base model',
        'controlled_initialization':'all calibration targets available at clock0; not a continuous strict-lag warm-up',
        'fit_schema':'original distribution_fits.rho is estimated rho; DGP rho comes from condition; performance.rho retains DGP rho',
    }
    (out/'DIAGNOSTIC_SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary))


if __name__=='__main__':main()
