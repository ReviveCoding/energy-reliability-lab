"""Independent numerical checks for the DeviceGuard mechanism, not a DP proof.

Run from the package root with ``python -m common.audit_privacy``. The Gaussian
mixture integral is evaluated independently of the accountant's finite sum.
"""
from pathlib import Path
import argparse
import json
import math
import numpy as np
from scipy.integrate import quad
from deviceguard.deviceguard import (poisson_gaussian_rdp, privacy_bound,
                                    distortion, clip_households)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    records = []
    for q, sigma in [(0.125, 2.0), (0.02, 1.4), (0.4, 3.0)]:
        for order in (2, 3, 6, 10):
            def integrand(z):
                log_ratio = np.logaddexp(math.log1p(-q),
                                        math.log(q)+z/sigma-0.5/sigma**2)
                return math.exp(order*log_ratio-0.5*z*z-0.5*math.log(2*math.pi))
            integral, quadrature_error = quad(integrand, -14, 14+order/sigma,
                                              epsabs=1e-12, epsrel=1e-12)
            independent = math.log(integral)/(order-1)
            candidate = float(poisson_gaussian_rdp(q, sigma, np.array([order]))[0])
            error = abs(independent-candidate)
            assert error < 1e-10, (q, sigma, order, error)
            records.append(dict(q=q, sigma=sigma, order=order,
                                finite_sum=candidate, numerical_integral=independent,
                                absolute_error=error, integral_error_estimate=quadrature_error))
    rng = np.random.default_rng(98235)
    episodes, households, p = 3, 8, 5
    gradients = rng.normal(size=(episodes, households, p))
    diagonal = np.array([0.1, 0.4, 1.0, 1.7, 3.0])
    a = rng.normal(size=(3, 7, p))
    gram = np.einsum('skd,ske->sde', a, a)
    clip, sigma, lr, normalizer = 1.0, 2.0, 0.08, 8.0
    computed = distortion(diagonal, gradients, gram, clip, sigma, lr, normalizer)
    clipped, _ = clip_households(gradients, diagonal, clip)
    whitened_norms = np.linalg.norm(clipped/np.sqrt(diagonal), axis=-1)
    assert whitened_norms.max() <= clip+1e-12
    # Conditional empirical loss uses explicit output responses, not gram traces.
    bias = -lr*(clipped-gradients).sum(axis=1)/normalizer
    noise = -lr*sigma*clip/normalizer * rng.normal(size=(40000, episodes, p))*np.sqrt(diagonal)
    delta = bias[None, :, :]+noise
    output_delta = np.einsum('skd,ned->nsek', a, delta)
    empirical = np.mean(np.sum(output_delta**2, axis=-1), axis=(0,2))
    relative_error = np.abs(empirical-computed['total'])/computed['total']
    assert np.max(relative_error) < .025, relative_error
    result = {
        'purpose': 'Independent numerical audit; not a replacement for a mathematical privacy proof or a secure deployment review',
        'accountant_integral_checks': records,
        'max_accountant_absolute_error': max(v['absolute_error'] for v in records),
        'max_whitened_contribution_norm': float(whitened_norms.max()),
        'conditional_distortion_formula': computed['total'].tolist(),
        'conditional_distortion_monte_carlo': empirical.tolist(),
        'monte_carlo_relative_error': relative_error.tolist(),
        'monte_carlo_draws_per_episode': 40000,
        'per_run_privacy': privacy_bound(.125, 2., 160, 1e-6),
        'adjacency': 'add/remove one entire household',
    }
    out = args.output or Path(__file__).resolve().parents[1]/'results'/'privacy_audit.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='accountant_integral_checks'}, indent=2))


if __name__ == '__main__':
    main()
