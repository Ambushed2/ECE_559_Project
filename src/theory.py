"""The quantities that test the additive log-odds theory (claims C1-C3).

THE THEORY
----------
Dominoes draws the digit independently of the vehicle image given y, so under
the training distribution the Bayes log-odds of the TRUE class are additive:

    gamma*(x) = l_v(x) + s(x) * logit(p)

    l_v(x)  vehicle evidence for the true class (measured by probes.py)
    s(x)    +1 if the digit agrees with the label (majority), -1 if not (minority)
    logit(p) = log(p / (1 - p)), the digit's evidence under the training prior

If an exit approximates this, its signed margin gamma_k (true-class logit
minus other-class logit) should be roughly a scaled copy of it. The theory's
claims (named C1-C3 to keep them apart from the hand-written predictions
P1, P2, P4 in notes/predictions.md):

    C1  beta_s / beta_l ~ logit(p)                 tested by T1
    C2  minority accuracy ~ fraction of minority   tested by T2
        inputs whose vehicle evidence beats the digit's pull
    C3  the worst-group routing gain depends on p  (the p sweep itself)

    T1  OLS  gamma_k ~ beta_l * l_{v,k} + beta_s * s + c, per exit.
    T2  Minority accuracy at exit k vs. the fraction of minority inputs with
        l_{v,k} > logit(p) (a minority input is correct iff its vehicle
        evidence outweighs the digit's), and a fitted version with
        beta_s / beta_l in place of logit(p).

analysis.py runs these on real runs, with the data discipline described there.
(T3 and T4, an exit-selection AUC and theory-simulated routing, were dropped
from scope on 2026-11-22.)
"""

import numpy as np


def logit(p):
    return float(np.log(p / (1 - p)))


def signed_margins(logits, y):
    """gamma (N, K): logit of the true class minus logit of the other class.

    Positive = the exit is correct. Binary classification only.
    """
    n = len(y)
    true = logits[np.arange(n), :, y]                # (N, K)
    other = logits[np.arange(n), :, 1 - y]
    return true - other


def majority_sign(y, a):
    """s: +1 where the digit agrees with the label (majority), -1 otherwise."""
    return np.where(a == y, 1.0, -1.0)


def ols(gamma, l, s):
    """Least-squares fit gamma ~ beta_l * l + beta_s * s + c.

    Returns dict with beta_l, beta_s, c and ratio = beta_s / beta_l. Plain OLS
    (no weighting); s is +/-1, so beta_s is half the majority-minority gap in
    mean margin at equal vehicle evidence.
    """
    X = np.column_stack([l, s, np.ones_like(l)])
    (bl, bs, c), *_ = np.linalg.lstsq(X, gamma, rcond=None)
    return {"beta_l": float(bl), "beta_s": float(bs), "c": float(c), "ratio": float(bs / bl)}


def ols_batch(gamma, l, s):
    """OLS for many resamples at once: inputs (R, n) -> arrays (R,) of
    beta_l, beta_s, c. Solves the 3x3 normal equations per resample."""
    X = np.stack([l, s, np.ones_like(l)], axis=-1)             # (R, n, 3)
    xtx = np.einsum("rni,rnj->rij", X, X)
    xty = np.einsum("rni,rn->ri", X, gamma)
    b = np.linalg.solve(xtx, xty[..., None])[..., 0]           # (R, 3)
    return b[:, 0], b[:, 1], b[:, 2]


def predicted_minority_accuracy(l_minority, threshold):
    """T2 (claim C2): fraction of minority inputs whose vehicle evidence exceeds the
    threshold (logit(p) for the theory, beta_s / beta_l for the fitted version)."""
    return float(np.mean(l_minority > threshold))

