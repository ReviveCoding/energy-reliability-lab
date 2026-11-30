"""Post-run analytical/code audit only; no method, protocol, or result edits.

Recomputes family events from Gaussian pair noise and conditionally checks the
frozen direction geometry with independent Gaussian Monte Carlo. This is not
additional predictive performance evidence and is not used for method tuning.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import sys
sys.dont_write_bytecode = True
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
import run
from core import ref, legacy

HERE = Path(__file__).resolve().parent


def main():
    cfg = json.loads((HERE/'protocol.json').read_text())
    sig = cfg['pair_noise_std_kwh']
    cert = pd.read_csv(HERE/'results/certificate_per_seed.csv', float_precision='round_trip')
    menu = pd.read_csv(HERE/'results/menu_audit.csv', float_precision='round_trip')
    cache, noises = {}, []
    for seed in cfg['seeds']:
        bank = ref.make_bank(run.rng(cfg, seed, 30), cfg['audit_menu_size'])
        banks = legacy.factorial_banks(bank)
        noise = run.rng(cfg, seed, 31).normal(0, sig, (len(bank.s0), cfg['target_total_pairs']))
        noises.append(noise.ravel())
        for mechanism,strength in cfg['mechanisms'].items():
            for cell in cfg['cells']:
                b, degraded = banks[cell]
                truth = legacy.residual_response(b,strength,degraded)
                cache[(seed,mechanism,cell)] = (truth,noise)
    groups = {key:g.sort_values('point_index') for key,g in menu.groupby(['seed','mechanism','cell','method'])}
    errors, events, specs = [], [], []
    for row in cert.itertuples():
        key = row.seed,row.mechanism,row.cell,row.method
        g = groups[key]
        w = g.weight.to_numpy(); d = np.array([json.loads(x) for x in g.directions_json])
        counts = g.replications.to_numpy(int)
        truth,noise = cache[key[:3]]
        exact_observed = truth+np.array([noise[i,:count].mean() for i,count in enumerate(counts)])
        errors.append(float(np.max(abs(g.observed_mean.to_numpy()-exact_observed))))
        moment_error = d.T@(w*(exact_observed-truth))
        variance = np.sum((w*w*sig*sig/counts)[:,None]*d*d,axis=0)
        critical = norm.ppf(1-row.alpha_family/row.certificate_tests)
        actual = bool(np.all(moment_error <= critical*np.sqrt(variance)+1e-12))
        assert actual == row.family_confidence_event_contains_truth
        assert d.shape[1] == row.family_size
        events.append({'seed':row.seed,'mechanism':row.mechanism,'cell':row.cell,'method':row.method,
                       'family_size':row.family_size,'certificate_tests':row.certificate_tests,
                       'observed_family_event_failure':not actual,
                       'maximum_standardized_moment_error':float(np.max(moment_error/np.sqrt(variance)))})
        if row.seed in (18103,18433,18769) and row.mechanism=='weak_order' and row.method in ('common_k1_uniform','common_k4_uniform'):
            specs.append((key,w,d,counts,variance,float(critical),row.alpha_family))
    assert max(errors) < 1e-14
    ef = pd.DataFrame(events)
    perseed = ef.groupby('seed').observed_family_event_failure.agg(['size','sum','mean']).reset_index()
    perseed.columns=['seed','family_events','failures','failure_fraction']
    # Independent audit-noise simulation conditional on final fitted directions.
    # Used only to diagnose normalization, never for candidate choice or fitting.
    mc_seed, mc_n = 771810399, 200000
    z = np.random.default_rng(mc_seed).normal(size=(mc_n,cfg['audit_menu_size']))
    mc = []
    for key,w,d,counts,variance,critical,alpha in specs:
        loading = (w*sig/np.sqrt(counts))[:,None]*d
        projected = z@loading
        fail = np.any(projected > critical*np.sqrt(variance)[None,:],axis=1)
        estimate = float(fail.mean())
        mc.append({'seed_conditioned':key[0],'mechanism':key[1],'cell':key[2],'method':key[3],
                   'conditional_family_failure_estimate':estimate,
                   'monte_carlo_standard_error':float(np.sqrt(estimate*(1-estimate)/mc_n)),
                   'family_alpha_upper_bound':alpha,'monte_carlo_draws':mc_n})
    merged_noise = np.concatenate(noises)
    out = {'status':'passed','purpose':'diagnose certificate failure accounting and known Gaussian variance; no retuning',
        'event_unit':'one fixed method x seed x mechanism x cell; conjunction across its K candidate moment events; uniform over lambda',
        'row_count':len(cert),'candidate_rows_not_independent_events':4032,
        'all_recomputed_event_flags_match':True,'max_observed_mean_reconstruction_error_kwh':max(errors),
        'sigma_contract':'0.04 kWh is added once to a paired residual response, not to each of two rollouts',
        'per_point_mean_noise_variance':'sigma^2/count; candidate moment variance=sum_i w_i^2 d_ik^2 sigma^2/count_i',
        'configured_pair_noise_std_kwh':sig,'generated_noise_count':len(merged_noise),
        'generated_noise_mean_kwh':float(merged_noise.mean()),'generated_noise_sd_kwh':float(merged_noise.std(ddof=1)),
        'family_event_failures':int(ef.observed_family_event_failure.sum()),
        'top_two_seed_failures':int(perseed.nlargest(2,'failures').failures.sum()),
        'per_seed':perseed.to_dict('records'),
        'conditional_gaussian_mc_seed':mc_seed,'conditional_gaussian_mc':mc,
        'not_independent_binomial_2496':True,
        'reason_harm_can_be_zero':'Upper bound can miss the exact negative risk difference while that difference remains below zero; acceptance need not become harmful.',
        'validity_interpretation':'Conditional theoretical guarantee follows the fixed known-Gaussian construction, not empirical absence of harmful adoption. No global family guarantee over methods or cells.'}
    (HERE/'CERTIFICATE_EVENT_RECHECK.json').write_text(json.dumps(out,indent=2)+'\n')
    ef.to_csv(HERE/'certificate_event_recomputed.csv',index=False)
    print(json.dumps({'status':'passed','all_flags_match':True,'event_failures':out['family_event_failures'],
                      'top_two_seed_failures':out['top_two_seed_failures'],
                      'pair_noise_sd':out['generated_noise_sd_kwh'],
                      'max_mean_reconstruction_error':max(errors),
                      'conditional_mc_min':min(r['conditional_family_failure_estimate'] for r in mc),
                      'conditional_mc_max':max(r['conditional_family_failure_estimate'] for r in mc)}))


if __name__ == '__main__': main()
