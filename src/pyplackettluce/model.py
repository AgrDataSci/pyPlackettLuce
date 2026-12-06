"""Fitting and inference for the Plackett-Luce model (``PlackettLuce`` in R)."""
from __future__ import annotations

import math
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

from ._likelihood import Design, FitData
from .network import adjacency, choices, connectivity
from .qvcalc import qvcalc_default
from .rankings import (AggregatedRankings, GroupedRankings, Rankings, as_rankings,
                       na_omit)

__all__ = ["PlackettLuce", "PlackettLuceModel", "Coef", "SummaryPlackettLuce", "ItemPar"]


class Coef(pd.Series):
    """Coefficients of a Plackett-Luce model (``coef.PlackettLuce``).

    A pandas Series with the attributes ``ref``, ``log`` and ``const`` that R
    stores, so it can be passed back as ``start``.
    """

    _metadata = ["ref", "log", "const"]

    @property
    def _constructor(self):
        return Coef


class ItemPar(pd.Series):
    """Item parameters with their covariance (``itempar`` in R)."""

    _metadata = ["ref", "alias", "vcov", "model"]

    @property
    def _constructor(self):
        return ItemPar


class SummaryPlackettLuce:
    """Summary of a Plackett-Luce model (``summary.PlackettLuce``)."""

    def __init__(self, call, deviance, aic, df_residual, iter, coefficients, df):
        self.call = call
        self.deviance = deviance
        self.aic = aic
        self.df_residual = df_residual
        self.iter = iter
        self.coefficients = coefficients
        self.df = df

    def __repr__(self):
        tab = self.coefficients.copy()
        p = tab["Pr(>|z|)"]
        stars = pd.cut(p, [-np.inf, 0.001, 0.01, 0.05, 0.1, np.inf],
                       labels=["***", "**", "*", ".", " "]).astype(object).fillna("")
        out = tab.copy()
        out["Estimate"] = tab["Estimate"].map(lambda v: f"{v:.4f}")
        out["Std. Error"] = tab["Std. Error"].map(lambda v: "NA" if pd.isna(v) else f"{v:.4f}")
        out["z value"] = tab["z value"].map(lambda v: "NA" if pd.isna(v) else f"{v:.3f}")
        out["Pr(>|z|)"] = p.map(lambda v: "NA" if pd.isna(v) else ("< 2e-16" if v < 2e-16 else f"{v:.3g}"))
        out[""] = stars
        lines = [f"Call: {self.call}", "", "Coefficients:", out.to_string(), "---",
                 "Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1", "",
                 f"Residual deviance:  {self.deviance:.5g} on {self.df_residual:.5g} degrees of freedom",
                 f"AIC:  {self.aic:.5g} ",
                 f"Number of iterations: {self.iter}"]
        return "\n".join(lines)


def _ref_index(ref, names):
    """Translate a reference given by names or 1-based positions to 0-based."""
    if ref is None:
        return list(range(len(names)))
    if isinstance(ref, (str, int, np.integer)):
        ref = [ref]
    out = []
    for r in ref:
        if isinstance(r, str):
            if r not in names:
                raise ValueError("Could not match 'ref' to estimable coefficients")
            out.append(names.index(r))
        else:
            r = int(r)
            if not 1 <= r <= len(names):
                raise ValueError("Could not match 'ref' to estimable coefficients")
            out.append(r - 1)
    return out


def _optimise(fd, free, theta0, prior=None, tol=1e-7, maxit=500):
    """Maximise the log-likelihood (plus prior) over the free parameters.

    Quasi-Newton (L-BFGS) followed by Newton-Raphson steps with an exact
    Hessian, so the score is at machine precision on exit.
    """
    theta = theta0.copy()

    def full(x):
        t = theta.astype(x.dtype)
        t[free] = x
        return t

    def value(x):
        t = full(x)
        ll, g = fd.loglik_grad(t)
        if prior is not None:
            pv, pg = prior(t)
            ll = ll + pv
            g = g + pg
        return ll, g[free]

    def negll(x):
        ll, g = value(x)
        return -np.real(ll), -np.real(g)

    x = theta[free]
    n_iter = 0
    ll0, g0 = value(x)
    if len(x) and np.max(np.abs(g0)) < tol:
        return full(x), 0, True
    if len(x):
        opt = minimize(negll, x, jac=True, method="L-BFGS-B",
                       options={"maxiter": maxit, "gtol": 1e-9, "ftol": 1e-15})
        x = opt.x
        n_iter = int(opt.nit)
    ll, g = value(x)
    for _ in range(50):
        if not len(x) or np.max(np.abs(g)) < tol * 1e-3 or not np.all(np.isfinite(x)):
            break
        H = np.zeros((len(x), len(x)))
        base = x.astype(complex)
        for j in range(len(x)):
            t = base.copy()
            t[j] += 1e-30j
            H[:, j] = value(t)[1].imag / 1e-30
        H = 0.5 * (H + H.T)
        try:
            step = np.linalg.solve(-H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(-H, g, rcond=None)[0]
        size = 1.0
        while size > 1e-8:
            cand = x + size * step
            ll_c, g_c = value(cand)
            if np.isfinite(ll_c) and ll_c >= ll - 1e-10 * (1 + abs(ll)):
                break
            size /= 2
        else:
            break
        improved = abs(ll_c - ll)
        x, ll, g = cand, ll_c, g_c
        n_iter += 1
        if improved < 1e-14 * (1 + abs(ll)) and np.max(np.abs(g)) < tol:
            break
    converged = bool(np.all(np.isfinite(x)) and np.max(np.abs(g)) < max(tol, 1e-6)) if len(x) else True
    return full(x), n_iter, converged


METHODS = ("iterative scaling", "BFGS", "L-BFGS")


def _pagerank_start(R, weights, npseudo):
    """R's default starting worths: the leading eigenvector of the paired
    comparison matrix X scaled as ``X/colSums(X)``, which divides row i by
    the i-th column sum (scaled, undamped PageRank)."""
    from .network import adjacency
    X = np.asarray(adjacency(R, weights=weights), dtype=float)
    N = X.shape[0]
    if npseudo > 0:
        X = np.block([[X, np.full((N, 1), npseudo)],
                      [np.full((1, N), npseudo), np.zeros((1, 1))]])
    with np.errstate(divide="ignore", invalid="ignore"):
        Xn = X / X.sum(axis=0)[:, None]
    vals, vecs = np.linalg.eig(Xn)
    v = np.abs(vecs[:, np.argmax(np.abs(vals))])
    return v / np.sqrt(np.sum(v ** 2))


def _iterative_scaling(fd, theta0, npseudo, epsilon, steffensen, maxit, trace=False):
    """Iterative scaling with Steffensen acceleration, as the default method
    of R's PlackettLuce(): multiplicative updates of the worths, then of the
    tie parameters, until observed and expected sufficient statistics differ
    by less than ``epsilon``. Returns theta, the iteration count and the
    convergence code (0 converged, 1 not)."""
    M, T = fd.M, fd.T
    A, B = fd.B, fd.C

    def state(alpha, delta):
        ll, g = fd.loglik_grad(np.r_[np.log(alpha), np.log(delta)])
        expA = A - g[:M]
        dexpB = B - g[M:]
        return dict(alpha=alpha, delta=delta, expA=expA, dexpB=dexpB, logl=float(ll),
                    eps=np.abs(g))

    def one_update(res):
        alpha = res["alpha"] * A / res["expA"]
        if npseudo:
            alpha = alpha / alpha[-1]
        delta = res["delta"]
        if T:
            g = fd.loglik_grad(np.r_[np.log(alpha), np.log(delta)])[1]
            expB = (B - g[M:]) / delta
            delta = B / expB
        return state(alpha, delta)

    def accelerate(p, p1, p2):
        z = p2 != p1
        out = p2.copy()
        out[z] = p[z] - (p1[z] - p[z]) ** 2 / (p2[z] - 2 * p1[z] + p[z])
        return out

    res = state(np.exp(theta0[:M]), np.exp(theta0[M:]))
    conv = 0 if np.all(res["eps"] < epsilon) else 1
    if conv == 0:
        maxit = 0
    it = 0
    do_steffensen = False
    while it < maxit:
        if trace:
            print(f"iter {it}, loglik: {res['logl']}")
        it += 1
        res = one_update(res)
        if np.all(res["eps"] < epsilon):
            conv = 0
            break
        conv = 1
        if np.all(res["eps"] < steffensen) and not do_steffensen:
            do_steffensen = True
        if do_steffensen:
            res1 = one_update(res)
            if np.all(res1["eps"] < epsilon):
                res, conv = res1, 0
                break
            res2 = one_update(res1)
            if np.all(res2["eps"] < epsilon):
                res, conv = res2, 0
                break
            alpha = accelerate(res["alpha"], res1["alpha"], res2["alpha"])
            if np.all(alpha > 0):
                delta = accelerate(np.r_[1.0, res["delta"]], np.r_[1.0, res1["delta"]],
                                   np.r_[1.0, res2["delta"]])[1:]
                res = state(alpha, delta)
                if res["logl"] < res2["logl"]:
                    res = res2
                elif np.all(res["eps"] < epsilon):
                    conv = 0
                    break
            else:
                res = res2
    if trace:
        print(f"iter {it}, loglik: {res['logl']}")
    return np.r_[np.log(res["alpha"]), np.log(res["delta"])], it, conv


def _quasi_newton(fd, free, theta0, prior, method, maxit, control=None):
    """BFGS or L-BFGS on the log-worths and log tie parameters, the
    ``"BFGS"`` (optim) and ``"L-BFGS"`` (lbfgs) methods of R, here with
    scipy. Returns theta, the iterations (function and gradient counts) and
    the convergence code."""
    theta = theta0.copy()

    def negll(x):
        t = theta.copy()
        t[free] = x
        ll, g = fd.loglik_grad(t)
        if prior is not None:
            pv, pg = prior(t)
            ll, g = ll + pv, g + pg
        return -float(ll), -np.asarray(g, float)[free]

    opts = {"maxiter": int(maxit), "gtol": 1e-8}
    if method == "L-BFGS":
        opts["ftol"] = 1e-15
    opts.update(control or {})
    opt = minimize(negll, theta[free], jac=True,
                   method="BFGS" if method == "BFGS" else "L-BFGS-B", options=opts)
    theta[free] = opt.x
    counts = {"function": int(opt.nfev), "gradient": int(getattr(opt, "njev", opt.nfev))}
    return theta, counts, 0 if opt.success else 1


def _fit_adherence(fd, free, theta0, prior, method, maxit, maxit_outer, control, gamma, wa,
                   epsilon):
    """Estimate worths, tie parameters and adherence with a gamma prior on
    adherence, as R does: alternate a quasi-Newton fit of the worth and tie
    parameters for fixed adherence with a fit of the log-adherence for fixed
    worths, until the log-posterior changes by less than ``epsilon``
    (relative), or for at most ``maxit_outer`` rounds."""
    shape, rate = gamma["shape"], gamma["rate"]
    theta = theta0.copy()
    i, conv, logp = 0, 1, None
    while True:
        theta, _, _ = _quasi_newton(fd, free, theta, prior, method, maxit, control)
        if i == maxit_outer:
            break
        adh = fd.adherence
        ll = float(np.real(fd.loglik(theta)))
        if prior is not None:
            ll += float(np.real(prior(theta)[0]))
        logp_old = logp
        logp = ll + float(np.sum(wa * ((shape - 1) * np.log(adh) - rate * adh)))
        if i > 0 and abs(logp_old - logp) <= epsilon * (abs(logp) + epsilon):
            conv = 0
            break
        i += 1

        def negpost(u):
            a = np.exp(u)
            ll_a, _, gu = fd.loglik_grad_adherence(theta, a)
            val = ll_a + np.sum(wa * ((shape - 1) * u - rate * a))
            g = gu + wa * ((shape - 1) - rate * a)
            return -float(np.real(val)), -np.asarray(np.real(g), float)

        opts = {"maxiter": int(maxit), "gtol": 1e-8}
        if method == "L-BFGS":
            opts["ftol"] = 1e-15
        opt = minimize(negpost, np.log(fd.adherence), jac=True,
                       method="BFGS" if method == "BFGS" else "L-BFGS-B", options=opts)
        fd.adherence = np.exp(opt.x)
    return theta, i, conv, fd.adherence.copy(), logp


def PlackettLuce(rankings, npseudo=0.5, normal=None, gamma=None, adherence=None,
                 weights=None, na_action="omit", start=None,
                 method=None, epsilon=1e-7, steffensen=0.1,
                 maxit=(500, 10), trace=False, verbose=True, control=None):
    """Fit a Plackett-Luce model to rankings, with ties and partial rankings.

    Python port of ``PlackettLuce()`` from the R package PlackettLuce.

    Parameters
    ----------
    rankings : Rankings, AggregatedRankings, GroupedRankings or array-like
        Anything that :func:`as_rankings` accepts.
    npseudo : float, default 0.5
        Number of wins and losses added between each item and a
        hypothetical item. Keeps estimates finite when the network of wins
        is disconnected or weakly connected. Use 0 for maximum likelihood.
    normal : dict, optional
        Multivariate normal prior on the log-worths, ``{"mu": ..., "Sigma":
        ...}``. Sets ``npseudo`` to 0.
    gamma : dict or bool, optional
        Gamma prior on the adherence of each ranker, ``{"shape": ...,
        "rate": ...}``; ``True`` gives shape and rate 10. Adherence is then
        estimated together with the worths, alternating as in R. With
        grouped rankings the rankers are the groups, else each ranking.
    adherence : array-like, optional
        Fixed adherence for each ranker. Adherence above 1 sharpens the
        choices of a ranker, below 1 makes them noisier.
    weights : array-like, optional
        Weight of each ranking. Defaults to the frequencies of aggregated
        rankings. For grouped rankings, weights may be given per group.
    na_action : {"omit", None}
        Drop missing rankings of grouped rankings.
    start : array-like or Coef, optional
        Starting values on the raw scale (worths then tie parameters), or
        coefficients of an earlier fit.
    method : {"iterative scaling", "BFGS", "L-BFGS"}
        Fitting algorithm, as in R. Iterative scaling (the default) follows
        R step by step, from the same starting values, so iteration counts
        and estimates match R, also when ``maxit`` stops it early. With a
        normal prior iterative scaling cannot be used: the default switches
        to BFGS, and asking for iterative scaling is an error. BFGS and
        L-BFGS use scipy and reach the same optimum as R's optim and lbfgs.
    epsilon : float
        Iterative scaling stops when observed and expected sufficient
        statistics differ by less than ``epsilon``.
    steffensen : float
        Threshold on the same differences after which iterative scaling
        applies Steffensen acceleration.
    maxit : int or tuple
        Maximum number of iterations.
    trace : bool
        Print the log-likelihood at each iteration of iterative scaling.
    control : dict, optional
        Options passed to the scipy optimiser for BFGS and L-BFGS.
    verbose : bool
        Print notes when converting input to rankings.

    Returns
    -------
    PlackettLuceModel
    """
    call = "PlackettLuce(rankings = R)"
    # gamma prior on adherence: TRUE gives shape = rate = 10, as in R
    if gamma is False:
        gamma = None
    if gamma is True:
        gamma = {"shape": 10.0, "rate": 10.0}
    if gamma is not None:
        if set(gamma) != {"shape", "rate"}:
            raise ValueError("`gamma` must have elements `shape` and `rate`")
        gamma = {"shape": float(gamma["shape"]), "rate": float(gamma["rate"])}
        if gamma["shape"] != gamma["rate"]:
            warnings.warn("mean of adherence prior is not 1")
    grouped = isinstance(rankings, GroupedRankings)
    index = None
    if isinstance(rankings, AggregatedRankings):
        if weights is None:
            weights = rankings.freq
        rankings = rankings.ranking
    if grouped:
        index = rankings.index
        if weights is not None:
            weights = np.asarray(weights, dtype=float)
            if len(weights) == rankings.n_groups and len(weights) != len(index):
                weights = weights[index - 1]
            elif len(weights) == rankings.n_groups and len(weights) == len(index):
                weights = weights[index - 1]
        if na_action is not None:
            keep = ~rankings.rankings.is_na()
            if not keep.all():
                if weights is not None:
                    weights = weights[keep]
                rankings = na_omit(rankings)
                index = rankings.index
        R = rankings.rankings
    elif not isinstance(rankings, Rankings):
        R = as_rankings(rankings, verbose=verbose)
        if isinstance(R, AggregatedRankings):
            if weights is None:
                weights = R.freq
            R = R.ranking
    else:
        R = rankings
    items = list(R.items)
    N = len(items)
    nr = len(R)
    if weights is None:
        weights = np.ones(nr)
    weights = np.asarray(weights, dtype=float)
    if len(weights) != nr:
        raise ValueError("length(weights) == nr is not TRUE")
    if np.any(weights <= 0):
        raise ValueError("all(weights > 0L) is not TRUE")
    maxit_outer = maxit[1] if isinstance(maxit, (tuple, list)) and len(maxit) > 1 else 10
    maxit = maxit[0] if isinstance(maxit, (tuple, list)) else maxit
    if method is not None and method not in METHODS:
        raise ValueError("'arg' should be one of \"iterative scaling\", \"BFGS\", \"L-BFGS\"")
    # rankers: the groups of grouped rankings, else one per ranking
    ranker = None
    if grouped:
        ranker = np.asarray(index, dtype=np.int64)
    elif adherence is not None or gamma is not None:
        ranker = np.arange(1, nr + 1)
    wa = None
    if adherence is not None:
        adherence = np.asarray(adherence, dtype=float)
        if len(adherence) != ranker.max():
            raise ValueError("length(adherence) == max(ranker) is not TRUE")
        if np.any(adherence <= 0):
            raise ValueError("all(adherence > 0L) is not TRUE")
    elif gamma is not None:
        adherence = np.ones(ranker.max())
    if gamma is not None:
        wa = np.bincount(ranker - 1, weights=weights, minlength=ranker.max())
    if normal is not None or gamma is not None:
        if method == "iterative scaling":
            raise ValueError('when a prior is specified, `method` cannot be '
                             '`"iterative scaling"`')
        method = method or "BFGS"
    if normal is not None:
        if method == "iterative scaling":
            raise ValueError('when a prior is specified, `method` cannot be '
                             '`"iterative scaling"`')
        method = method or "BFGS"
    method = method or "iterative scaling"

    Kinv = mu = None
    if normal is not None:
        npseudo = 0
        if set(normal) != {"mu", "Sigma"}:
            raise ValueError("`normal` must have elements `mu` and `Sigma`")
        mu = np.asarray(normal["mu"], dtype=float)
        Sigma = np.asarray(normal["Sigma"], dtype=float)
        if len(mu) != N:
            raise ValueError("`length(normal$mu)` is not equal to the number of items")
        if Sigma.shape != (N, N):
            raise ValueError("`normal$Sigma` is not a square matrix with number of rows "
                             "equal to the number of items")
        Kinv = np.linalg.inv(Sigma)
    if npseudo < 0:
        raise ValueError("npseudo >= 0L is not TRUE")
    if npseudo == 0 and normal is None:
        conn = connectivity(adjacency(R, weights=weights), verbose=False)
        if conn["no"] > 1:
            raise ValueError("Network is not fully connected - cannot estimate all "
                             "item parameters with npseudo = 0")

    design = Design(R.matrix)
    r0 = None if ranker is None else ranker - 1
    fd = design.data(weights, npseudo=npseudo, adherence=adherence, ranker=r0)
    T = fd.T
    M = fd.M
    theta0 = np.zeros(M + T)
    if normal is not None:
        theta0[:N] = mu
    if start is not None:
        start_arr = np.asarray(start, dtype=float)
        if len(start_arr) != N + T:
            raise ValueError(f"`start` does not specify enough values for {N} item"
                             + (f" and {T} tie parameters" if T else ""))
        alpha, delta = start_arr[:N], start_arr[N:]
        if isinstance(start, Coef):
            if start.log:
                alpha = np.exp(alpha + start.const)
                delta = np.exp(delta)
            else:
                alpha = alpha * start.const
        lam = np.log(alpha)
        if npseudo > 0:
            lam = lam - (np.log(alpha).mean() if not isinstance(start, Coef) else 0.0)
        theta0[:N] = lam
        theta0[M:] = np.log(delta)
    if start is None and normal is None:
        # R's default start: PageRank worths and tie parameters of 0.1
        alpha0 = _pagerank_start(R, weights, npseudo)
        if npseudo > 0:
            alpha0 = alpha0 / alpha0[-1]
        theta0[:M] = np.log(alpha0)
        theta0[M:] = np.log(0.1)
    if npseudo > 0:
        free = np.r_[0:N, M:M + T]
    elif normal is not None:
        free = np.arange(M + T)
    else:
        free = np.r_[1:N, M:M + T]

    prior = None
    if normal is not None:
        def prior(t):
            lam = t[:N]
            diff = lam - mu
            val = -0.5 * diff @ Kinv @ diff
            g = np.zeros(len(t), dtype=t.dtype)
            g[:N] = -(Kinv @ diff)
            return val, g

    logp = None
    if gamma is not None:
        theta, n_iter, conv, adherence, logp = _fit_adherence(
            fd, free, theta0, prior, method, maxit, maxit_outer, control, gamma, wa, epsilon)
    elif method == "iterative scaling":
        theta, n_iter, conv = _iterative_scaling(fd, theta0, npseudo > 0, epsilon, steffensen,
                                                 maxit, trace=trace)
    elif maxit == 0:
        theta, n_iter, conv = theta0, {"function": 0, "gradient": 0}, 0
    else:
        theta, n_iter, conv = _quasi_newton(fd, free, theta0, prior, method, maxit, control)
    if npseudo == 0 and normal is None:
        # identify the scale by the first item (R leaves it free, coef()
        # divides by the reference)
        theta[:N] -= theta[0]
    converged = conv == 0
    if not converged:
        warnings.warn("Iterations have not converged.")
    logposterior = None
    if gamma is not None:
        logposterior = logp
    elif normal is not None:
        logposterior = float(np.real(fd.loglik(theta) + prior(theta)[0]))

    lam = theta[:N]
    ld = theta[M:]
    obs = design.data(weights, npseudo=0, tie_orders=fd.tie_orders, adherence=adherence,
                      ranker=r0)
    theta_obs = np.r_[lam, ld]
    loglik = float(obs.loglik(theta_obs))
    null_loglik = float(obs.loglik(np.zeros(N + T)))
    sizes = design.set_size
    W = np.bincount(design.choice_set, weights=weights[design.choice_rank], minlength=len(design.sets))
    orders = [1] + fd.tie_orders
    n_poss = np.array([sum(math.comb(int(p), d) for d in orders) for p in sizes])
    n = float(W @ n_poss)
    sum_freq = float(W.sum())
    rank = N + T - 1
    alpha = np.exp(lam)
    coefficients = pd.Series(np.r_[alpha, np.exp(ld)], index=items + [f"tie{d}" for d in fd.tie_orders])
    model = PlackettLuceModel(
        call=call,
        coefficients=coefficients,
        loglik=loglik,
        null_loglik=null_loglik,
        df_residual=n - sum_freq - rank,
        df_null=n - sum_freq,
        rank=rank,
        logposterior=logposterior,
        normal=None if normal is None else {"mu": mu, "invSigma": Kinv},
        iter=n_iter,
        rankings=R,
        weights=weights,
        ties=[1] + fd.tie_orders,
        conv=0 if converged else 1,
        npseudo=npseudo,
        design=design,
        index=index,
        adherence=adherence,
        ranker=ranker,
        gamma=gamma,
    )
    return model


class PlackettLuceModel:
    """A fitted Plackett-Luce model (class ``PlackettLuce`` in R).

    Methods follow the R generics: :meth:`coef`, :meth:`vcov`,
    :meth:`summary`, :meth:`logLik`, :meth:`deviance`, :meth:`AIC`,
    :meth:`itempar`, :meth:`qvcalc`, :meth:`fitted`, :meth:`simulate` and
    :meth:`estfun`. The same names are also available as functions, so
    ``coef(mod, log=False)`` works as in R.
    """

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)
        self._vcov_cache = None

    # -- basic quantities --------------------------------------------------
    @property
    def items(self):
        return list(self.rankings.items)

    @property
    def n_items(self):
        return len(self.rankings.items)

    @property
    def tie_names(self):
        return [f"tie{d}" for d in self.ties[1:]]

    def _lam(self):
        return np.log(self.coefficients.to_numpy()[: self.n_items])

    def _ld(self):
        return np.log(self.coefficients.to_numpy()[self.n_items:])

    def logLik(self):
        """Log-likelihood of the observed rankings, with ``df`` = rank."""
        return LogLik(self.loglik, df=self.rank, nobs=None)

    def deviance(self):
        return -2.0 * self.loglik

    def AIC(self, k=2):
        return -2.0 * self.loglik + k * self.rank

    def BIC(self):
        return -2.0 * self.loglik + math.log(len(self.rankings)) * self.rank

    def df_residual_(self):
        return self.df_residual

    # -- coefficients --------------------------------------------------------
    def coef(self, ref=1, log=True, type="all"):
        """Coefficients (``coef.PlackettLuce``).

        Parameters
        ----------
        ref : int, str, list or None
            Reference item(s), 1-based position or name. The mean log-worth
            of the reference items is set to zero. ``None`` uses all items.
            Ignored when ``log=False``.
        log : bool
            Log-worths and log tie parameters when True. Worths that sum to
            one and tie parameters on the raw scale when False.
        type : {"all", "worth", "ties"}
        """
        if type not in ("all", "worth", "ties"):
            raise ValueError("`type` must be 'all', 'worth' or 'ties'")
        N = self.n_items
        alpha = self.coefficients.to_numpy()[:N]
        delta = self.coefficients.to_numpy()[N:]
        names = self.items + self.tie_names
        if not log:
            const = alpha.sum()
            vals = np.r_[alpha / const, delta]
            refidx = None
        else:
            refidx = _ref_index(ref, self.items)
            lam = np.log(alpha)
            const = lam[refidx].mean()
            vals = np.r_[lam - const, np.log(delta)]
        if type == "ties":
            return pd.Series(vals[N:], index=names[N:])
        if type == "worth":
            vals, names = vals[:N], names[:N]
        out = Coef(vals, index=names)
        out.ref = None if refidx is None else [r + 1 for r in refidx]
        out.log = log
        out.const = const
        return out

    def _adherence_fd(self, npseudo=0):
        r0 = None if getattr(self, "ranker", None) is None else self.ranker - 1
        return self.design.data(self.weights, npseudo=npseudo, tie_orders=self.ties[1:],
                                adherence=getattr(self, "adherence", None), ranker=r0)

    def _vcov_base(self, type="expected"):
        """Covariance of the log-scale parameters with the first item as
        reference (or of all log-worths under a normal prior)."""
        cache = self._vcov_cache if isinstance(self._vcov_cache, dict) else {}
        self._vcov_cache = cache
        key = type if getattr(self, "gamma", None) is not None else "expected"
        if key in cache:
            return cache[key]
        N = self.n_items
        T = len(self.ties) - 1
        fd = self._adherence_fd()
        theta = np.r_[self._lam(), self._ld()]
        if getattr(self, "gamma", None) is not None:
            # Information for worth and tie parameters with the estimated
            # log-adherence eliminated, as R's vcov.PlackettLuce: the
            # expected information adds back the (y - mu) * d2 eta terms
            # that the observed information carries for the nonlinear
            # adherence, then the gamma prior on log-adherence.
            Htt, Hut, Huu = fd.adherence_information(theta, self.adherence)
            info = -Htt
            BL = -Hut
            BR = -Huu
            if type == "expected":
                _, _, gu = fd.loglik_grad_adherence(theta, self.adherence)
                BL[:, :N] += fd.ranker_scores(theta, self.adherence)[:, :N]
                BR = BR + gu
            elif type != "observed":
                raise ValueError("'arg' should be one of \"expected\", \"observed\"")
            wa = np.bincount(self.ranker - 1, weights=self.weights, minlength=len(self.adherence))
            BR = BR + self.gamma["rate"] * self.adherence * wa
            info = info - BL.T @ (BL / BR[:, None])
        else:
            info = -fd.hessian(theta)
        V = np.zeros((N + T, N + T))
        if self.normal is not None:
            info[:N, :N] += self.normal["invSigma"]
            V = np.linalg.inv(info)
        else:
            keep = np.arange(1, N + T)
            V[np.ix_(keep, keep)] = np.linalg.inv(info[np.ix_(keep, keep)])
        V = 0.5 * (V + V.T)
        cache[key] = V
        return V

    def vcov(self, ref=1, type="expected"):
        """Covariance matrix of the log-scale coefficients (``vcov``).

        Without estimated adherence the expected and observed information
        are equal. With adherence estimated under a gamma prior the model is
        nonlinear in its parameters, and ``type`` chooses the expected
        (default) or observed information, as in R. The adherence
        parameters are accounted for, but only the block for the worth and
        tie parameters is returned.
        """
        N = self.n_items
        T = len(self.ties) - 1
        V = self._vcov_base(type)
        refidx = _ref_index(ref, self.items)
        C = np.eye(N + T)
        C[:N, refidx] -= 1.0 / len(refidx)
        V = C @ V @ C.T
        names = self.items + self.tie_names
        return pd.DataFrame(V, index=names, columns=names)

    def summary(self, ref=1):
        """Coefficient table with standard errors and z tests."""
        coefs = self.coef(ref=ref)
        se = np.sqrt(np.clip(np.diag(self.vcov(ref=ref)), 0, None))
        se = se.astype(float)
        ref_ = coefs.ref
        if ref_ is not None and len(ref_) == 1:
            se[ref_[0] - 1] = np.nan
        z = coefs.to_numpy() / se
        p = 2 * stats.norm.cdf(-np.abs(z))
        tab = pd.DataFrame({"Estimate": coefs.to_numpy(), "Std. Error": se,
                            "z value": z, "Pr(>|z|)": p}, index=coefs.index)
        return SummaryPlackettLuce(self.call, self.deviance(), self.AIC(), self.df_residual,
                                   self.iter, tab, self.rank)

    def itempar(self, ref=None, alias=True, vcov=True, log=False):
        """Item parameters under a chosen constraint (``itempar``).

        With ``log=False`` (default) the worths of the reference items sum to
        one. With ``log=True`` the log-worths of the reference items have
        mean zero. The covariance matrix is in the ``vcov`` attribute.
        """
        N = self.n_items
        lam = self._lam()
        refidx = _ref_index(ref, self.items)
        if log:
            D = np.eye(N)
            D[:, refidx] -= 1.0 / len(refidx)
            coefs = D @ lam
        else:
            alpha = np.exp(lam)
            denom = alpha[refidx].sum()
            coefs = alpha / denom
        V = None
        if vcov:
            Vb = self.vcov(ref=1).to_numpy()[:N, :N]
            if log:
                V = D @ Vb @ D.T
            else:
                V = np.diag(alpha) @ Vb @ np.diag(alpha)
                Dm = np.zeros((N, N))
                nonref = [k for k in range(N) if k not in refidx]
                for k in nonref:
                    Dm[k, k] = 1.0 / denom
                Dm[:, refidx] = -alpha[:, None] / denom ** 2
                for k in refidx:
                    Dm[k, k] += 1.0 / denom
                V = Dm @ V @ Dm.T
            V = pd.DataFrame(V, index=self.items, columns=self.items)
        names = list(self.items)
        alias_ = True
        if not alias:
            a = refidx[0]
            alias_ = {names[a]: a + 1}
            coefs = np.delete(coefs, a)
            names = names[:a] + names[a + 1:]
            if V is not None:
                V = V.drop(index=V.index[a], columns=V.columns[a])
        out = ItemPar(coefs, index=names)
        out.ref = [r + 1 for r in refidx]
        out.alias = alias_
        out.vcov = V
        out.model = "PlackettLuce"
        return out

    def qvcalc(self, ref=1):
        """Quasi-variances of the log-worths (``qvcalc.PlackettLuce``)."""
        N = self.n_items
        coefs = self.coef(ref=ref)
        vc = self.vcov(ref=ref)
        return qvcalc_default(vc.iloc[:N, :N], estimates=coefs.to_numpy()[:N], modelcall=self.call)

    # -- scores, fitted and simulation --------------------------------------
    def estfun(self, ref=1):
        """Score contributions per ranking (``estfun.PlackettLuce``)."""
        N = self.n_items
        T = len(self.ties) - 1
        fd = self._adherence_fd()
        E = fd.estfun(np.r_[self._lam(), self._ld()])
        names = self.items + self.tie_names
        df = pd.DataFrame(E, columns=names)
        if ref is not None:
            if isinstance(ref, str):
                if ref in self.items:
                    df = df.drop(columns=ref)
            else:
                df = df.drop(columns=names[int(ref) - 1])
        return df

    def fitted(self, aggregate=True, free=True):
        """Fitted probabilities of the observed choices (``fitted``).

        Returns a data frame with the choices, the alternatives, the ranking
        (1-based, a list when aggregated), the fitted probability and the
        weight ``n``.
        """
        ch = choices(self.rankings, names=False)
        N = self.n_items
        alpha = self.coefficients.to_numpy()[:N]
        d = self.ties
        delta = np.zeros(max(d) + 1)
        delta[d] = np.r_[1.0, self.coefficients.to_numpy()[N:]]
        if free:
            ch = ch[ch["alternatives"].map(len) != 1].reset_index(drop=True)
        lam0 = np.log(alpha)
        adh = getattr(self, "adherence", None)
        fitted = []
        for c, a, rk in zip(ch["choices"], ch["alternatives"], ch["ranking"]):
            c0 = [k - 1 for k in c]
            a0 = [k - 1 for k in a]
            # with adherence each log-worth is scaled by the ranker's adherence
            lam = lam0 if adh is None else adh[self.ranker[rk - 1] - 1] * lam0
            num = delta[len(c0)] * np.exp(lam[c0].mean())
            den = 0.0
            for k in d:
                if k > len(a0):
                    continue
                if k == 1:
                    den += np.exp(lam[a0]).sum()
                else:
                    from ._likelihood import esp_loo
                    den += delta[k] * esp_loo(np.exp(lam[a0] / k)[None, :], k)[0][0]
            fitted.append(num / den)
        ch["fitted"] = fitted
        ch["n"] = self.weights[ch["ranking"].to_numpy() - 1].astype(int)
        if aggregate and adh is not None:
            warnings.warn("`aggregate` ignored when `object$adherence` is not `NULL`")
            return ch
        if aggregate:
            key = [str(c) + "|" + str(a) for c, a in zip(ch["choices"], ch["alternatives"])]
            first = {}
            for k, kk in enumerate(key):
                first.setdefault(kk, k)
            rows = []
            for kk, k in first.items():
                members = [j for j, x in enumerate(key) if x == kk]
                rows.append({"choices": ch.at[k, "choices"],
                             "alternatives": ch.at[k, "alternatives"],
                             "ranking": [int(ch.at[j, "ranking"]) for j in members],
                             "fitted": ch.at[k, "fitted"],
                             "n": int(ch["n"].iloc[members].sum())})
            ch = pd.DataFrame(rows)
        return ch

    def simulate(self, nsim=1, seed=None, multinomial=False, max_combinations=20000):
        """Simulate rankings of the same items from the fitted model.

        Returns a dict of Rankings named ``sim_1``, ``sim_2``, ...
        Each simulated ranking ranks the same items as the observed one.
        """
        rng = np.random.default_rng(seed)
        mat = self.rankings.matrix
        N = self.n_items
        alpha = self.coefficients.to_numpy()[:N]
        d = self.ties
        delta = np.zeros(max(d) + 1)
        delta[d] = np.r_[1.0, self.coefficients.to_numpy()[N:]]
        sets = [np.flatnonzero(r > 0) for r in mat]
        out = {}
        if len(d) == 1 and not multinomial:
            for s in range(nsim):
                R = np.zeros_like(mat)
                for i, objs in enumerate(sets):
                    e = rng.exponential(size=len(objs)) / alpha[objs]
                    order = objs[np.argsort(e, kind="stable")]
                    R[i, order] = np.arange(1, len(objs) + 1)
                out[f"sim_{s + 1}"] = Rankings(R, self.items)
            return out
        ncomb = sum(math.comb(N, k) for k in d)
        if ncomb > max_combinations:
            raise ValueError(f"simulate.PlackettLuce needs to decide between {ncomb} combinations "
                             f"of items, but 'max_combinations' is {max_combinations}")
        combs = [c for k in d for c in combinations(range(N), k)]
        probs = np.array([delta[len(c)] * np.prod(alpha[list(c)]) ** (1 / len(c)) for c in combs])
        for s in range(nsim):
            R = np.zeros_like(mat)
            for i, objs in enumerate(sets):
                left = set(objs.tolist())
                j = 1
                while left:
                    ok = np.array([set(c) <= left for c in combs])
                    p = probs * ok
                    pick = combs[rng.choice(len(combs), p=p / p.sum())]
                    for k in pick:
                        R[i, k] = j
                    left -= set(pick)
                    j += 1
            out[f"sim_{s + 1}"] = Rankings(R, self.items)
        return out

    # -- printing ----------------------------------------------------------
    def __repr__(self):
        cf = self.coef()
        return f"Call: {self.call}\n\nCoefficients:\n{cf.round(4).to_string()}"


class LogLik(float):
    """Log-likelihood value with degrees of freedom (class ``logLik``)."""

    def __new__(cls, value, df=None, nobs=None):
        obj = float.__new__(cls, value)
        obj.df = df
        obj.nobs = nobs
        return obj

    def __repr__(self):
        return f"'log Lik.' {float(self):.7g} (df={self.df})"
