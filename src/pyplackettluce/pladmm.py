"""Plackett-Luce models with a linear predictor for log-worth (``pladmm``).

A port of ``pladmm()`` and its methods in the R package PlackettLuce, which
fits the model by the alternating directions method of multipliers (ADMM)
of Yildiz et al. (2020), itself ported to R from the Python code at
https://github.com/neu-spiral/FastAndAccurateRankingRegressionFunctions.
The steps, defaults and stopping rules follow the R code, so estimates and
iteration counts match R.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy import stats

from .model import ItemPar, LogLik, SummaryPlackettLuce
from .rankings import AggregatedRankings, GroupedRankings, Rankings, as_rankings

__all__ = ["pladmm", "PLADMM", "model_spec"]

EPS = np.finfo(float).eps


# ---------------------------------------------------------------------------
# helpers ported from utils.R
# ---------------------------------------------------------------------------
def _norm(x):
    """``norm`` of PlackettLuce's utils.R (scaled by abs(max(x)), as in R)."""
    x = np.asarray(x, dtype=float).ravel()
    m = abs(x.max())
    with np.errstate(invalid="ignore", divide="ignore"):
        return m * np.sqrt(np.sum((x / m) ** 2))


def convert_to_orderings(R):
    """Orderings (1-based item indices, best first, 0 padded) from dense
    rankings, as the internal ``convert_to_orderings`` in R."""
    mat = R.matrix if isinstance(R, Rankings) else np.asarray(R)
    n_items = mat.shape[1]
    out = np.zeros(mat.shape, dtype=np.int64)
    for r, row in enumerate(mat):
        ranked = np.flatnonzero(row > 0)
        o = ranked[np.argsort(row[ranked], kind="stable")] + 1
        out[r, :len(o)] = o
    return out


class _Pairs:
    """Index arrays over every (ordering, position, later item) triple, in
    the loop order of the R code, for vectorised updates."""

    def __init__(self, orderings):
        O = np.asarray(orderings, dtype=np.int64)
        self.O = O
        M, n = O.shape
        self.M, self.n = M, n
        self.k = (O != 0).sum(axis=1)
        rr, ii, ll = [], [], []
        for r in range(M):
            o = O[r, :self.k[r]] - 1
            for i in range(self.k[r]):
                for j in range(i + 1, self.k[r]):
                    rr.append(r)
                    ii.append(i)
                    ll.append(o[j])
        self.r = np.array(rr, dtype=np.int64)
        self.i = np.array(ii, dtype=np.int64)
        self.loser = np.array(ll, dtype=np.int64)
        # winner of each triple: the item at position i
        self.winner = O[self.r, self.i] - 1 if len(rr) else np.array([], dtype=np.int64)
        # items as 0-based indices, with n standing for "no item" (worth 0)
        self.O0 = np.where(O > 0, O - 1, n)

    def remaining(self, pi, eps=EPS):
        """Sum of worth of the items not yet chosen at each position, as the
        R loop computes it (start with the total plus eps, subtract each
        winner in turn)."""
        pe = np.r_[pi, 0.0]
        P = pe[self.O0]
        S = np.empty(P.shape)
        S[:, 0] = P.sum(axis=1) + eps
        for i in range(1, self.n):
            S[:, i] = S[:, i - 1] - P[:, i - 1]
        return S


def est_Pij(n, pairs, weights):
    """Empirical probability that item i beats item j (``est_Pij``)."""
    P = np.zeros((n, n))
    np.add.at(P, (pairs.winner, pairs.loser), np.asarray(weights, float)[pairs.r])
    S = P + P.T
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(S > 0, P / S, P)


def init_exp_beta(X, weights, Pij):
    """Least squares starting values for beta (``init_exp_beta``)."""
    n, p = X.shape
    auto = np.zeros((p, p))
    cross = np.zeros(p)
    W = float(np.sum(weights))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            xij = X[i] - X[j]
            auto += np.outer(xij, xij)
            a, b = Pij[i, j], Pij[j, i]
            if a > 0 and b > 0:
                s = a / b
            elif a == 0 and b == 0:
                s = 1.0
            elif a == 0:
                s = 1.0 / W
            else:
                s = W
            cross += np.log(s) * xij
    return np.linalg.solve(auto, cross)


def statdist(generator, v_init, n_iter=500, rtol=1e-4):
    """Stationary distribution of a Markov chain by power iteration
    (``statdist(method = "power")``)."""
    n = generator.shape[0]
    eps = 1.0 / np.max(np.abs(generator))
    A = (np.eye(n) + eps * generator).T
    normAest = np.sqrt(np.max(np.abs(A).sum(axis=1)) * np.max(np.abs(A).sum(axis=0)))
    v = np.asarray(v_init, float)
    v = v / _norm(v)
    Av = A @ v
    for _ in range(n_iter):
        v = Av / _norm(Av)
        Av = A @ v
        lam = v @ Av
        if _norm(Av - v * lam) < rtol * normAest:
            break
    return v / v.sum()


def objective(pi, orderings, weights, eps=EPS, pairs=None):
    """Log-likelihood of the orderings given worths (``objective``)."""
    pairs = _Pairs(orderings) if pairs is None else pairs
    pe = np.r_[np.asarray(pi, float), 0.0]
    P = pe[pairs.O0]
    # sum of worth from position i to the end, as sum(pi[orderings[r, i:n]])
    S = np.cumsum(P[:, ::-1], axis=1)[:, ::-1]
    w = np.asarray(weights, float)
    ll = 0.0
    for r in range(pairs.M):
        for i in range(pairs.k[r]):
            ll += w[r] * np.log(P[r, i] + eps) - w[r] * np.log(S[r, i] + eps)
    return ll


# ---------------------------------------------------------------------------
# ADMM (admm_log.R)
# ---------------------------------------------------------------------------
class _ADMMLog:
    def __init__(self, pairs, X, weights):
        self.pairs = pairs
        self.n = X.shape[0]
        self.X_tilde = np.column_stack([np.ones(self.n), X])
        self.weights = np.asarray(weights, float)
        XtX = self.X_tilde.T @ self.X_tilde
        self.X_ls = np.linalg.solve(XtX, self.X_tilde.T)

    def fit_log(self, rho, pi, beta, u, gamma=1.0, eps=EPS):
        x_beta = self.X_tilde @ beta
        pi = self.ilsrx_log(rho, pi, x_beta, u, eps=eps)
        u = u + gamma * (x_beta - np.log(pi + eps))
        beta = self.X_ls @ (np.log(pi + eps) - u)
        return pi, beta, u

    def ilsrx_log(self, rho, pi, x_beta, u, n_iter=500, rtol=1e-4, eps=EPS):
        n = self.n
        pr = self.pairs
        wr = self.weights
        it = 0
        while True:
            sigmas = rho * (np.log(pi + eps) - x_beta - u) / (pi + eps)
            pi_sigmas = pi * sigmas
            minus = np.flatnonzero(sigmas < 0)
            plus = np.flatnonzero(sigmas >= 0)
            chain = np.zeros((n, n))
            if len(minus) and len(plus):
                scaled = sigmas[plus] / pi_sigmas[minus].sum()
                chain[np.ix_(plus, minus)] = scaled[:, None] * pi_sigmas[minus][None, :]
            if len(pr.r):
                S = pr.remaining(pi, eps)
                vals = wr[pr.r] / S[pr.r, pr.i]
                np.add.at(chain, (pr.loser, pr.winner), vals)
            chain = chain - np.diag(chain.sum(axis=1))
            pi_prev = pi
            pi = statdist(chain, v_init=pi, n_iter=n_iter, rtol=rtol)
            it += 1
            if (np.sqrt(np.sum((pi_prev - pi) ** 2)) < rtol * np.sqrt(np.sum(pi ** 2))
                    or it >= n_iter):
                return pi


def pladmm_fit(orderings, X, weights, start=None, rho=1.0, maxit=500, rtol=1e-4, pairs=None):
    """Low level fit (``pladmm_fit``). ``X`` is the model matrix with the
    intercept in the first column."""
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    weights = np.asarray(weights, dtype=float)
    pairs = _Pairs(orderings) if pairs is None else pairs
    pi_iter = np.full(n, 1.0 / n)
    u_iter = np.zeros(n)
    if start is None:
        Pij = est_Pij(n, pairs, weights)
        beta = np.r_[0.0, init_exp_beta(X[:, 1:], weights, Pij)]
        beta[0] = -np.log(np.sum(np.exp(X @ beta)))
    else:
        beta = np.asarray(start, dtype=float).copy()
    tilde_pi = np.exp(X @ beta)
    obj = [objective(tilde_pi, orderings, weights, pairs=pairs)]
    admm = _ADMMLog(pairs, X[:, 1:], weights)
    conv = False
    it = 0
    for _ in range(int(maxit)):
        pi_prev, tilde_prev = pi_iter, tilde_pi
        pi_iter, beta, u_iter = admm.fit_log(rho, pi_iter, beta, u_iter)
        tilde_pi = np.exp(X @ beta)
        obj.append(objective(tilde_pi, orderings, weights, pairs=pairs))
        it += 1
        conv = (_norm(pi_prev - pi_iter) < rtol * _norm(pi_iter)
                and _norm(tilde_prev - tilde_pi) < rtol * _norm(tilde_pi))
        if conv:
            break
    # R counts one more than the number of updates: its loop variable `iter`
    # is set by `for` and then incremented in the body
    return dict(coefficients=beta, pi=pi_iter, u=u_iter, tilde_pi=tilde_pi,
                loglik=np.array(obj), iter=it + 1 if it else 0, conv=conv, rho=rho, maxit=maxit, rtol=rtol)


# ---------------------------------------------------------------------------
# model matrix for the worth formula
# ---------------------------------------------------------------------------
def _factor_levels(s):
    if isinstance(s.dtype, pd.CategoricalDtype):
        used = set(s.dropna())
        return [l for l in s.cat.categories if l in used]
    vals = pd.unique(s.dropna())
    return sorted(vals, key=lambda v: (str(type(v)), v))


def _is_factor(s):
    return (isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object
            or pd.api.types.is_string_dtype(s.dtype) or s.dtype == bool)


def model_spec(formula, data, contrasts=None, items=None, xlevels=None):
    """Model matrix of a one-sided formula such as ``"~ acetic + gluconic"``
    (``model_spec`` in R).

    Numeric columns enter as they are. Text, boolean and categorical columns
    are factors, coded by treatment contrasts (first level as baseline) or
    by sum contrasts with ``contrasts={"x": "contr.sum"}``. Terms are joined
    by ``+``; the model must keep its intercept.

    Returns a dict with ``x`` (DataFrame, one row per item), ``terms``,
    ``assign``, ``xlevels``, ``contrasts`` and ``formula``.
    """
    contrasts = dict(contrasts or {})
    f = formula.strip()
    if "~" in f:
        lhs, rhs = f.split("~", 1)
        if lhs.strip():
            raise ValueError("the worth formula is one-sided, as `~ x1 + x2`")
    else:
        rhs = f
    terms = [t.strip() for t in rhs.split("+") if t.strip()]
    if any(t in ("0", "-1") or t.startswith("-") for t in terms) or re.search(r"-\s*1", rhs):
        raise ValueError("`formula` must contain an intercept")
    terms = [t for t in terms if t != "1"]
    for t in terms:
        if not re.fullmatch(r"[A-Za-z_.][A-Za-z0-9_.]*", t):
            raise NotImplementedError(f"term `{t}`: only main effects of columns are supported")
    data = pd.DataFrame(data)
    if isinstance(data.index, pd.RangeIndex):
        rownames = [str(i + 1) for i in data.index]
    else:
        rownames = [str(i) for i in data.index]
    data = data.reset_index(drop=True)
    n = len(data)
    if items is not None and n != len(items):
        raise ValueError("length of variables in `formula` does not match the number of items")
    cols = {"(Intercept)": np.ones(n)}
    assign = [0]
    xlev = {} if xlevels is None else dict(xlevels)
    for k, t in enumerate(terms, start=1):
        if t not in data.columns:
            raise KeyError(f"variable `{t}` not found in `data`")
        s = data[t]
        if _is_factor(s):
            levels = xlev.get(t) or _factor_levels(s)
            xlev[t] = levels
            vals = s.to_numpy()
            if contrasts.get(t, "contr.treatment") == "contr.sum":
                for j, l in enumerate(levels[:-1], start=1):
                    cols[f"{t}{j}"] = np.where(vals == l, 1.0,
                                               np.where(vals == levels[-1], -1.0, 0.0))
                    assign.append(k)
            else:
                for l in levels[1:]:
                    cols[f"{t}{l}"] = (vals == l).astype(float)
                    assign.append(k)
        else:
            cols[t] = s.to_numpy(dtype=float)
            assign.append(k)
    x = pd.DataFrame(cols)
    x.index = list(items) if items is not None else rownames
    return dict(x=x, terms=terms, assign=np.array(assign), xlevels=xlev, contrasts=contrasts,
                formula="~ " + " + ".join(terms) if terms else "~ 1")


# ---------------------------------------------------------------------------
# user interface
# ---------------------------------------------------------------------------
def _df_residual(orderings, weights, rank):
    n = (orderings != 0).sum(axis=1)
    w = np.asarray(weights, float)
    return float(np.sum(w * (n * (n + 1) / 2 - 1)) - np.sum(w * (n - 1)) - rank)


def pladmm(rankings, formula, data=None, weights=None, start=None, contrasts=None, rho=1,
           n_iter=500, rtol=1e-4):
    """Plackett-Luce model with a linear predictor for log-worth
    (``pladmm`` in R).

    The log-worth of each item is a linear function of item covariates,
    log(alpha_i) = beta_0 + beta_1 x_i1 + ... + beta_p x_ip, with beta_0 set
    so that the worths sum to one. The parameters are estimated by ADMM
    (Yildiz et al. 2020). Rankings may be partial but not tied.

    Parameters
    ----------
    rankings : Rankings, AggregatedRankings or data accepted by
        :func:`as_rankings`
    formula : str
        One-sided formula for log-worth, such as ``"~ acetic + gluconic"``.
    data : DataFrame
        One row per item, in the order of the items of ``rankings``.
    weights : array-like, optional
        Weight per ranking. The frequencies of aggregated rankings.
    start : array-like, optional
        Starting values for the coefficients, intercept first.
    contrasts : dict, optional
        ``{"factor": "contr.sum"}`` for sum contrasts.
    rho : float
        Penalty parameter of the augmented likelihood.
    n_iter : int
        Maximum number of iterations.
    rtol : float
        Convergence tolerance.

    Notes
    -----
    The R function is marked as a prototype whose interface may change.
    """
    call = (f"pladmm(rankings = ..., formula = {formula}, rho = {rho}"
            + (f", rtol = {rtol}" if rtol != 1e-4 else "") + ")")
    if isinstance(rankings, AggregatedRankings):
        if weights is None:
            weights = np.asarray(rankings.freq, float)
        rankings = rankings.ranking
    elif not isinstance(rankings, Rankings):
        rankings = as_rankings(rankings)
    orderings = convert_to_orderings(rankings)
    if weights is None:
        weights = np.ones(len(orderings))
    weights = np.asarray(weights, dtype=float)
    spec = model_spec(formula, data, contrasts=contrasts, items=rankings.items)
    fit = pladmm_fit(orderings, spec["x"].to_numpy(), weights, start=start, rho=rho,
                     maxit=n_iter, rtol=rtol)
    return PLADMM(fit, spec, orderings, weights, rankings.items, call=call)


class PLADMM:
    """A fitted Plackett-Luce model with a linear predictor for log-worth
    (class ``PLADMM`` in R).

    Attributes
    ----------
    coefficients : Series
        Intercept and slopes of the linear predictor.
    pi : Series
        Worths estimated by the last ADMM step.
    tilde_pi : Series
        Worths predicted by the linear predictor, exp(x @ coefficients).
    x : DataFrame
        Model matrix, one row per item.
    loglik : array
        Log-likelihood at each iteration; the last is the fit.
    """

    def __init__(self, fit, spec, orderings, weights, items, call=""):
        items = list(items)
        names = list(spec["x"].columns)
        self.coefficients = pd.Series(fit["coefficients"], index=names)
        self.pi = pd.Series(fit["pi"], index=items)
        self.u = pd.Series(fit["u"], index=items)
        self.tilde_pi = pd.Series(fit["tilde_pi"], index=items)
        self.loglik = fit["loglik"]
        self.iter = fit["iter"]
        self.conv = fit["conv"]
        self.rho, self.maxit, self.rtol = fit["rho"], fit["maxit"], fit["rtol"]
        self.x = spec["x"]
        self.spec = spec
        self.terms = spec["terms"]
        self.xlevels = spec["xlevels"]
        self.contrasts = spec["contrasts"]
        self.formula = spec["formula"]
        self.orderings = orderings
        self.weights = np.asarray(weights, float)
        self.items = items
        self.rank = self.x.shape[1] - 1
        self.df_residual = _df_residual(orderings, self.weights, self.rank)
        self.call = call
        self._vcov = None

    # -- basic methods --------------------------------------------------
    def coef(self):
        return self.coefficients.copy()

    def logLik(self):
        return LogLik(float(self.loglik[-1]), df=self.rank)

    def deviance(self):
        return -2.0 * float(self.loglik[-1])

    def AIC(self, k=2):
        return -2.0 * float(self.loglik[-1]) + k * self.rank

    def vcov(self):
        """Inverse of the observed information of the slopes
        (``vcov.PLADMM``). The intercept is fixed by the constraint."""
        if self._vcov is not None:
            return self._vcov.copy()
        alpha = self.tilde_pi.to_numpy()
        X1 = self.x.to_numpy()[:, 1:]
        p = X1.shape[1]
        Xa = X1 * alpha[:, None]
        H = np.zeros((p, p))
        for r, o in enumerate(self.orderings):
            k = int((o != 0).sum())
            for i in range(k - 1):
                items = o[i:k] - 1
                a = alpha[items].sum()
                xa = Xa[items].sum(axis=0)
                H += self.weights[r] * (np.outer(xa, xa) / a ** 2 - X1[items].T @ Xa[items] / a)
        names = list(self.x.columns[1:])
        return pd.DataFrame(np.linalg.inv(-H), index=names, columns=names)

    def summary(self):
        cf = self.coefficients
        se = pd.Series(np.nan, index=cf.index)
        V = self.vcov()
        se[V.index] = np.sqrt(np.diag(V.to_numpy()))
        z = cf / se
        tab = pd.DataFrame({"Estimate": cf, "Std. Error": se, "z value": z,
                            "Pr(>|z|)": 2 * stats.norm.cdf(-np.abs(z))})
        return SummaryPlackettLuce(self.call, self.deviance(), self.AIC(), self.df_residual,
                                   self.iter, tab, self.rank)

    def estfun(self):
        """Score contributions of each ranking to the slopes
        (``estfun.PLADMM``)."""
        res = pladmm_estfun(self.tilde_pi.to_numpy(), self.x.to_numpy(), self.orderings,
                            self.weights)
        return pd.DataFrame(res, columns=list(self.x.columns[1:]))

    def _newx(self, newdata):
        spec = model_spec(self.formula, newdata, contrasts=self.contrasts,
                          xlevels=self.xlevels)
        return spec["x"].reindex(columns=self.x.columns, fill_value=0.0)

    def itempar(self, ref=None, alias=True, vcov=True, log=False, x=None):
        """Item parameters (``itempar.PLADMM``): worths summing to one over
        ``ref`` items, or log-worths with mean zero over them."""
        X = self.x if x is None else x
        names = [str(i) for i in X.index]
        coefs = X.to_numpy() @ self.coefficients.to_numpy()
        n = len(coefs)
        if ref is None:
            refidx = list(range(n))
        else:
            ref = [ref] if isinstance(ref, (str, int, np.integer)) else list(ref)
            refidx = []
            for r in ref:
                if isinstance(r, str):
                    if r not in names:
                        raise ValueError("Could not match 'ref' to item names")
                    refidx.append(names.index(r))
                else:
                    if not 1 <= int(r) <= n:
                        raise ValueError("Could not match 'ref' to item names")
                    refidx.append(int(r) - 1)
        if log:
            D = np.eye(n)
            D[:, refidx] -= 1.0 / len(refidx)
            vals = D @ coefs
        else:
            alpha = np.exp(coefs)
            denom = alpha[refidx].sum()
            vals = alpha / denom
        V = None
        if vcov:
            X1 = X.to_numpy()[:, 1:]
            V0 = X1 @ self.vcov().to_numpy() @ X1.T
            if log:
                V = D @ V0 @ D.T
            else:
                V = np.diag(alpha) @ V0 @ np.diag(alpha)
                Dm = np.zeros((n, n))
                for k in range(n):
                    if k not in refidx:
                        Dm[k, k] = 1.0 / denom
                Dm[:, refidx] = -alpha[:, None] / denom ** 2
                for k in refidx:
                    Dm[k, k] += 1.0 / denom
                V = Dm @ V @ Dm.T
            V = pd.DataFrame(V, index=names, columns=names)
        alias_ = True
        if not alias:
            a = refidx[0]
            alias_ = {names[a]: a + 1}
            vals = np.delete(vals, a)
            names = names[:a] + names[a + 1:]
            if V is not None:
                V = V.drop(index=V.index[a], columns=V.columns[a])
        out = ItemPar(vals, index=names)
        out.ref = [r + 1 for r in refidx]
        out.alias = alias_
        out.vcov = V
        out.model = "PLADMM"
        return out

    def predict(self, newdata=None, type="lp", se_fit=False, **kwargs):
        """Linear predictor or item parameters, for the items of the fit or
        for new items (``predict.PLADMM``)."""
        X = self.x if newdata is None else self._newx(newdata)
        if type == "itempar":
            res = self.itempar(vcov=se_fit, x=X, **kwargs)
            if not se_fit:
                return pd.Series(res.to_numpy(), index=res.index)
            return dict(fit=pd.Series(res.to_numpy(), index=res.index),
                        se_fit=pd.Series(np.sqrt(np.diag(res.vcov.to_numpy())), index=res.index))
        if type != "lp":
            raise ValueError("type must be 'lp' or 'itempar'")
        fit = pd.Series(X.to_numpy() @ self.coefficients.to_numpy(), index=[str(i) for i in X.index])
        if not se_fit:
            return fit
        X1 = X.to_numpy()[:, 1:]
        V = X1 @ self.vcov().to_numpy() @ X1.T
        return dict(fit=fit, se_fit=pd.Series(np.sqrt(np.diag(V)), index=fit.index))

    def fitted(self):
        """The linear predictor of each item (``fitted.PLADMM``)."""
        return self.predict()

    def anova(self, *others):
        """Analysis of deviance: terms added in turn, or a comparison of
        nested models (``anova.PLADMM``)."""
        if others:
            models = [self, *others]
            n = {len(m.orderings) for m in models}
            if len(n) > 1:
                raise ValueError("the number of orderings is not the same for all models")
            dev = np.array([m.deviance() for m in models])
            df = np.array([m.df_residual for m in models])
            res = pd.DataFrame({"Resid. Df": df, "Resid. Dev": dev,
                                "Df": np.r_[np.nan, np.diff(df)],
                                "Deviance": np.r_[np.nan, np.diff(dev)]})
        else:
            nitem = self.orderings.shape[1]
            dev = [-2 * objective(np.full(nitem, 1.0 / nitem), self.orderings, self.weights)]
            df = [self.df_residual + self.rank]
            assign = self.spec["assign"]
            X = self.x.to_numpy()
            cf = self.coefficients.to_numpy()
            for i in range(1, len(self.terms) + 1):
                keep = assign <= i
                fit = pladmm_fit(self.orderings, X[:, keep], self.weights, start=cf[keep],
                                 rho=self.rho, maxit=self.maxit, rtol=self.rtol)
                dev.append(-2 * fit["loglik"][-1])
                df.append(df[0] - keep.sum() + 1)
            dev, df = np.array(dev), np.array(df, dtype=float)
            res = pd.DataFrame({"Df": np.r_[np.nan, -np.diff(df)],
                                "Deviance": np.r_[np.nan, -np.diff(dev)],
                                "Resid. Df": df, "Resid. Dev": dev})
            res.index = ["NULL"] + list(self.terms)
        with np.errstate(invalid="ignore"):
            res["Pr(>Chi)"] = stats.chi2.sf(np.abs(res["Deviance"]), np.abs(res["Df"]))
        return res

    def __repr__(self):
        cf = self.coefficients.map(lambda v: f"{v:.4f}")
        return f"Call: {self.call}\n\nCoefficients:\n{cf.to_string()}"


def pladmm_estfun(alpha, X, orderings, weights):
    """Score contributions per ranking for the slopes, as ``estfun.PLADMM``."""
    n_item = X.shape[0]
    rev = orderings[:, ::-1]
    rev = np.where(rev == 0, n_item + 1, rev)
    # unranked positions take worth 0, as c(alpha, 0)[revorder] in R
    A = np.r_[alpha, 0.0][rev - 1]
    den = np.cumsum(A, axis=1)
    res = np.zeros((len(rev), X.shape[1] - 1))
    for j in range(1, X.shape[1]):
        Xj = np.r_[X[:, j], 0.0][rev - 1]
        with np.errstate(invalid="ignore", divide="ignore"):
            p2 = np.nansum(np.cumsum(Xj * A, axis=1) / den, axis=1)
        res[:, j - 1] = Xj.sum(axis=1) - p2
    return np.asarray(weights, float)[:, None] * res
