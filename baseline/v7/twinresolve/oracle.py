"""Analytic conditional tails for controlled Gaussian-mixture experiments.

Oracle parameters are evaluation-only privileged knowledge. The query API
accepts only arrived releases, not realized targets or a full future stream.
The generated target is iid given its fixed mixture law.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import logsumexp, ndtr


@dataclass(frozen=True)
class KnownLaw:
    weights: tuple
    means: tuple
    variances: tuple
    scenario: str
    test_n: int
    shock_fraction: float = .5
    release_bias: float = .8

    def _observation_model(self, issue_id, stage):
        if stage not in (0, 1, 2):
            raise ValueError("only arrived stages 0, 1, 2")
        if stage == 0 or self.scenario == "uninformative":
            return np.empty(0), np.empty((0, 0)), np.empty(0, int)
        if self.scenario == "duplicate":
            return np.array([.15]), np.array([[.65**2]]), np.array([0])
        bias = np.array([.15, .03])[:stage]
        if self.scenario == "release_bias_shift" and issue_id >= int(self.test_n*self.shock_fraction):
            bias = bias + self.release_bias
        if self.scenario == "correlated":
            cov = np.array([[.65**2, .65*.45*.9], [.65*.45*.9, .45**2]])
        else:
            cov = np.diag([.65**2, .2**2])
        return bias, cov[:stage, :stage], np.arange(stage)

    def posterior(self, issue_id, stage, arrived):
        arrived = np.asarray(arrived, float)
        if arrived.shape != (stage,) or not np.isfinite(arrived).all():
            raise ValueError("exactly the arrived release prefix is required")
        pi = np.asarray(self.weights, float)
        means = np.asarray(self.means, float)
        variances = np.asarray(self.variances, float)
        bias, noise, cols = self._observation_model(issue_id, stage)
        if not len(cols):
            return pi.copy(), means.copy(), variances.copy()
        observed = arrived[cols] - bias
        one = np.ones(len(cols))
        inv_noise = np.linalg.inv(noise)
        post_var = 1/(1/variances + one@inv_noise@one)
        post_mean = post_var*(means/variances + one@inv_noise@observed)
        log_likelihood = []
        for mu, var in zip(means, variances):
            cov = noise + var*np.outer(one, one)
            diff = observed-mu
            _, logdet = np.linalg.slogdet(cov)
            log_likelihood.append(-.5*(len(cols)*np.log(2*np.pi)+logdet+diff@np.linalg.solve(cov, diff)))
        log_weight = np.log(pi)+log_likelihood
        weight = np.exp(log_weight-logsumexp(log_weight))
        return weight, post_mean, post_var

    def tails(self, issue_id, stage, arrived, lower, upper):
        if lower > upper:
            raise ValueError("ordered interval required")
        pi, mu, var = self.posterior(issue_id, stage, arrived)
        sd = np.sqrt(var)
        return np.array([pi@ndtr((lower-mu)/sd), pi@ndtr((mu-upper)/sd)])


def controlled_track(seed, track, cfg):
    if track == "known_gaussian":
        weights, means, variances = (1.,), (0.,), (1.,)
    elif track == "known_skew_mixture":
        weights, means, variances = (.75, .25), (-.45, 1.35), (.45**2, .65**2)
    else:
        raise ValueError(track)
    rng = np.random.default_rng(seed)
    def draw(n):
        component = rng.choice(len(weights), size=n, p=weights)
        return np.asarray(means)[component]+np.sqrt(np.asarray(variances)[component])*rng.normal(size=n)
    cal, y = draw(cfg['controlled_calibration_n']), draw(cfg['controlled_test_n'])
    return cal, y, dict(weights=weights, means=means, variances=variances)
