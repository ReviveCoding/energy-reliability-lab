"""A frozen local surrogate for normalized issued-endpoint movement.

It is not a controller regret loss. For a small tail error e, this matrix
equals the squared first-order change of the two normalized endpoints when
the issued mixture weights receive one gradient perturbation.
"""
import numpy as np
from reference import tails


def endpoint_matrix(issue, score_scale, rate):
    w, b = issue.weights, issue.experts
    h = np.diag(w)-np.outer(w, w)
    j = (2/issue.alpha)*np.column_stack([b[:, 0], -b[:, 1]])
    a = rate*(b.T@h@j)/(score_scale**2)
    return a.T@a/2


def arrival_matrix(current_issue, historical_issue, score_scale, rate):
    """Local endpoint sensitivity at the first issue affected by a hint.

    All expert endpoints and the already realized update graph are held fixed.
    The historical gradient belongs to the immutable original interval.
    This is not the total derivative through subsequent controller dynamics.
    """
    w, b = current_issue.weights, current_issue.experts
    h = np.diag(w)-np.outer(w, w)
    old = historical_issue.experts
    j = (2/historical_issue.alpha)*np.column_stack([old[:, 0], -old[:, 1]])
    a = rate*(b.T@h@j)/(score_scale**2)
    return a.T@a/2


def record(issue, features, matrix):
    x, base, mask = features
    return (x.copy(), base.copy(), mask.copy(), matrix.copy(),
            issue.lower, issue.upper, issue.issue_id)


def new_learner(kind, cfg):
    # Reuse exactly the v6 probability class, optimizer and regularization.
    return tails.TailCalibrator('brier' if kind == 'brier' else 'geometry', cfg)
