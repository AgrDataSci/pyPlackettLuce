"""Quasi-variances, as in the R package qvcalc (Firth, 2003; Firth and de
Menezes, 2004)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

__all__ = ["QV", "qvcalc_default"]


class QV:
    """Quasi-variances of a set of parameters (class ``qv`` in R).

    Attributes
    ----------
    qvframe : DataFrame
        Columns estimate, SE, quasiSE and quasiVar.
    relerrs : Series
        Relative errors of the quasi standard errors for each simple
        contrast.
    covmat : DataFrame
        The covariance matrix the quasi-variances approximate.
    """

    def __init__(self, covmat, qvframe, relerrs, modelcall=None):
        self.covmat = covmat
        self.qvframe = qvframe
        self.relerrs = relerrs
        self.modelcall = modelcall

    def worst_errors(self):
        """Worst relative errors over all contrasts (``worstErrors``)."""
        covmat = np.asarray(self.covmat, dtype=float)
        qvmat = np.diag(self.qvframe["quasiVar"].to_numpy())
        n = covmat.shape[0]
        first = covmat[0]
        J = np.ones((n, n))
        r_cov = covmat + first[0] * J - np.outer(first, np.ones(n)) - np.outer(np.ones(n), first)
        r_cov = r_cov[1:, 1:]
        r_qv = (qvmat + qvmat[0, 0] * J)[1:, 1:]
        inv_sqrt = np.linalg.inv(np.linalg.cholesky(r_cov).T)
        ev = np.linalg.eigvalsh(inv_sqrt.T @ r_qv @ inv_sqrt)
        return np.sqrt([ev.min(), ev.max()]) - 1

    def summary(self):
        """Print the frame and the worst relative errors, as R does."""
        print(self.qvframe.to_string())
        simple = (round(100 * self.relerrs.min(), 1), round(100 * self.relerrs.max(), 1))
        overall = np.round(100 * self.worst_errors(), 1)
        print(f"Worst relative errors in SEs of simple contrasts (%):  {simple[0]} {simple[1]}")
        print(f"Worst relative errors over *all* contrasts (%):  {overall[0]} {overall[1]}")

    def __repr__(self):
        return repr(self.qvframe)

    def plot(self, ax=None, xlab=None, ylab="estimate", main=None, levelnames=None,
             ylim=None, **kwargs):
        """Comparison intervals of plus or minus two quasi standard errors."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots()
        f = self.qvframe
        x = np.arange(1, len(f) + 1)
        est = f["estimate"].to_numpy()
        qse = f["quasiSE"].to_numpy()
        ax.errorbar(x, est, yerr=2 * qse, fmt="o", color="black", capsize=0, **kwargs)
        ax.set_xticks(x)
        ax.set_xticklabels(levelnames or list(f.index), rotation=90)
        if xlab:
            ax.set_xlabel(xlab)
        if ylab:
            ax.set_ylabel(ylab)
        if main:
            ax.set_title(main)
        if ylim is not None:
            ax.set_ylim(ylim)
        return ax


def qvcalc_default(covmat, estimates=None, labels=None, modelcall=None):
    """Quasi-variances for a covariance matrix (``qvcalc.default``).

    The quasi-variances q minimise the squared differences between
    log(q_i + q_j) and the log-variance of each simple contrast i - j.
    """
    names = list(covmat.index) if isinstance(covmat, pd.DataFrame) else labels
    V = np.asarray(covmat, dtype=float)
    n = V.shape[0]
    if n <= 2:
        raise ValueError("qvcalc works only for factors with 3 or more levels")
    if names is None:
        names = [str(k + 1) for k in range(n)]
    i, j = [], []
    for a in range(n - 1):
        for b in range(a + 1, n):
            i.append(a)
            j.append(b)
    i, j = np.array(i), np.array(j)
    var = V[i, i] + V[j, j] - 2 * V[i, j]
    if np.any(var <= 0):
        raise ValueError("not all contrasts have positive variance")
    y = np.log(var)

    def resid(q):
        s = q[i] + q[j]
        return y - np.log(np.where(s > 0, s, 1e-300))

    D = np.zeros((n, n))
    D[i, j] = var
    D[j, i] = var
    start = (D.sum(axis=1) - D.sum() / (2 * (n - 1))) / (n - 2)
    start = np.clip(start, 1e-6 * var.mean(), None)
    q = least_squares(resid, start, method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15).x
    frame = pd.DataFrame(
        {
            "estimate": np.full(n, np.nan) if estimates is None else np.asarray(estimates, dtype=float),
            "SE": np.sqrt(np.clip(np.diag(V), 0, None)),
            "quasiSE": np.sqrt(np.where(q > 0, q, np.nan)),
            "quasiVar": q,
        },
        index=names,
    )
    relerrs = pd.Series(np.sqrt(np.exp(-resid(q))) - 1,
                        index=[f"{names[a]},{names[b]}" for a, b in zip(i, j)])
    cov = pd.DataFrame(V, index=names, columns=names)
    return QV(cov, frame, relerrs, modelcall)
