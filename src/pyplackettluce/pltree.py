"""Plackett-Luce trees (``pltree`` in R).

A Plackett-Luce tree partitions grouped rankings by covariates, with a
separate Plackett-Luce model in each terminal node. The partitioning is
model-based recursive partitioning (MOB) as implemented by
``partykit::mob`` (Zeileis, Hothorn and Hornik, 2008): parameter
instability tests on the score contributions choose the splitting variable,
and the split point minimises the summed negative log-likelihood of the two
daughter nodes. This module reimplements the parts of partykit that pltree
uses, with the same defaults.
"""
from __future__ import annotations

import math
import re
import warnings
from importlib import resources

import numpy as np
import pandas as pd
from scipy import stats

from ._likelihood import Design
from .model import Coef, LogLik, PlackettLuce, _optimise, _ref_index
from .pladmm import (PLADMM, _Pairs, convert_to_orderings, model_spec, objective, pladmm_estfun,
                     pladmm_fit)
from .rankings import GroupedRankings, Rankings, _GroupRef, na_omit

__all__ = ["pltree", "PLTree", "plfit", "mob_control", "nodeids", "node_rules"]


def _beta_suplm():
    with resources.files("pyplackettluce").joinpath("data/mob_beta_suplm.csv").open() as f:
        return np.loadtxt(f, delimiter=",")


_BETA = None


def _logp_suplm(x, k, lam):
    """log p-value of the supLM statistic (Hansen 1997, as in partykit)."""
    global _BETA
    if _BETA is None:
        _BETA = _beta_suplm()
    if k > 40:
        def est(x, k, lam):
            return (-math.lgamma(k / 2) + k / 2 * math.log(x / 2) - x / 2
                    + math.log(abs(math.log(lam) * (1 - k / x) + 2 / x)))
        if x <= 1.5 * k:
            return (x / (1.5 * k)) ** math.sqrt(k) * est(1.5 * k, k, lam)
        return est(x, k, lam)
    beta = _BETA
    nb = beta.shape[1] - 1
    tau = lam if lam < 1 else 1 / (1 + math.sqrt(lam))
    b = beta[(k - 1) * 25:k * 25]
    dummy = b[:, :nb] @ (x ** np.arange(nb))
    dummy = dummy * (dummy > 0)
    pp = stats.chi2.logsf(dummy, b[:, nb])
    if tau == 0.5:
        return stats.chi2.logsf(x, k)
    if tau <= 0.01:
        return pp[24]
    if tau >= 0.49:
        with np.errstate(divide="ignore"):
            p = np.log((np.exp(np.log(0.5 - tau) + pp[0])
                        + np.exp(np.log(tau - 0.49) + stats.chi2.logsf(x, k))) * 100)
        if not np.isfinite(p):
            p = np.mean([pp[0], stats.chi2.logsf(x, k)])
        return p
    taua = (0.51 - tau) * 50
    tau1 = int(math.floor(taua))
    with np.errstate(divide="ignore"):
        p = np.log(np.exp(np.log(tau1 + 1 - taua) + pp[tau1 - 1])
                   + np.exp(np.log(taua - tau1) + pp[tau1]))
    if not np.isfinite(p):
        p = np.mean(pp[tau1 - 1:tau1 + 1])
    return p


def mob_control(alpha=0.05, bonferroni=True, minsize=None, maxdepth=math.inf,
                mtry=math.inf, trim=0.1, breakties=False, parm=None, dfsplit=True,
                prune=None, restart=True, verbose=False, caseweights=True,
                terminal="object", inner=None, model=True, numsplit="left",
                catsplit="binary", vcov="opg", ordinal="chisq", nrep=10000,
                minsplit=None, minbucket=None):
    """Control parameters of the tree, as ``partykit::mob_control``."""
    if minsize is None and minsplit is not None:
        minsize = minsplit
    if minsize is None and minbucket is not None:
        minsize = minbucket
    if vcov not in ("opg", "info", "sandwich"):
        raise ValueError("vcov must be 'opg', 'info' or 'sandwich'")
    if ordinal not in ("chisq", "max", "l2"):
        raise ValueError("ordinal must be 'chisq', 'max' or 'l2'")
    if ordinal != "chisq":
        raise NotImplementedError("only ordinal = 'chisq' is ported")
    if vcov != "opg":
        raise NotImplementedError("only vcov = 'opg' is ported")
    numsplit = "center" if numsplit == "centre" else numsplit
    return dict(alpha=alpha, bonferroni=bonferroni, minsize=minsize, maxdepth=maxdepth,
                mtry=mtry, trim=minsize if trim is None else trim, breakties=breakties,
                parm=parm, dfsplit=dfsplit, prune=prune, restart=restart, verbose=verbose,
                caseweights=caseweights, terminal=terminal,
                inner=terminal if inner is None else inner, model=model,
                numsplit=numsplit, catsplit=catsplit, vcov=vcov, ordinal=ordinal, nrep=nrep)


# ---------------------------------------------------------------------------
# fitting function used in each node
# ---------------------------------------------------------------------------
class _NodeData:
    """Shared structure for fast refits on subsets of the grouped rankings."""

    def __init__(self, G):
        self.G = G
        self.design = Design(G.rankings.matrix)
        self.items = list(G.items)


def plfit(y, x=None, ref=1, start=None, weights=None, offset=None, estfun=False,
          object=False, npseudo=0.5, normal=None, maxit=500, **kwargs):
    """Fit a Plackett-Luce model to grouped rankings for MOB (``plfit``).

    Returns a dict with ``coefficients`` (log scale, ``ref`` item as
    reference), ``ties``, ``objfun`` (negative log-likelihood), ``estfun``
    (score contributions per group, without the reference column) and
    ``object`` (the fitted model) when requested.
    """
    if x is not None or offset is not None:
        warnings.warn("unused argument(s): x, offset")
    G = y if isinstance(y, GroupedRankings) else y.G
    res = PlackettLuce(G, start=start, weights=weights, na_action=None, npseudo=npseudo,
                       normal=normal, maxit=maxit, **kwargs)
    ef = None
    if estfun:
        per = res.estfun(ref=ref).to_numpy()
        n_groups = G.n_groups
        ef = np.zeros((n_groups, per.shape[1]))
        np.add.at(ef, G.index - 1, per)
    return dict(coefficients=res.coef(ref=ref), ties=res.ties, objfun=-res.loglik,
                estfun=ef, object=res if object else None)


def _fast_fit(nd, groups_mask, gweights, npseudo, start=None, ref=1, estfun=False,
              tie_orders=None):
    """Refit on a subset of groups, reusing the shared design."""
    G = nd.G
    rank_w = gweights[G.index - 1] * groups_mask[G.index - 1]
    fd = nd.design.data(rank_w, npseudo=npseudo, tie_orders=tie_orders)
    N, M, T = fd.N, fd.M, fd.T
    theta0 = np.zeros(M + T)
    if start is not None and len(start) == N + T:
        theta0[:N] = start[:N] - start[:N].mean()
        theta0[M:] = start[N:]
    if npseudo > 0:
        free = np.r_[0:N, M:M + T]
    else:
        theta0[:N] -= theta0[0]
        free = np.r_[1:N, M:M + T]
    theta, _, conv = _optimise(fd, free, theta0, tol=1e-7)
    obs = nd.design.data(rank_w, npseudo=0, tie_orders=fd.tie_orders)
    th = np.r_[theta[:N], theta[M:]]
    out = dict(theta=th, ties=[1] + fd.tie_orders, objfun=-float(obs.loglik(th)), converged=conv)
    if estfun:
        per = obs.estfun(th)
        refidx = _ref_index(ref, nd.items)[0] if ref is not None else None
        if refidx is not None:
            per = np.delete(per, refidx, axis=1)
        ef = np.zeros((G.n_groups, per.shape[1]))
        np.add.at(ef, G.index - 1, per)
        out["estfun"] = ef[groups_mask.astype(bool)]
    return out


def _model_node_fit(G, mask, gweights, npseudo, ref, estfun, fit_args):
    """Fit the full PlackettLuce() model to the groups in ``mask``, as plfit()
    does, for models the fast path does not cover (estimated adherence)."""
    groups = np.flatnonzero(np.asarray(mask, float) > 0)
    sub = G[groups]
    w = np.asarray(gweights, float)[groups]
    args = {k: v for k, v in fit_args.items() if k not in ("start",)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = PlackettLuce(sub, weights=w, na_action=None, npseudo=npseudo, **args)
    out = dict(theta=np.r_[res._lam(), res._ld()], ties=res.ties, objfun=-float(res.loglik),
               converged=res.conv == 0)
    if estfun:
        per = res.estfun(ref=ref).to_numpy()
        ef = np.zeros((sub.n_groups, per.shape[1]))
        np.add.at(ef, sub.index - 1, per)
        out["estfun"] = ef
    return out


def _pladmm_node_fit(G, wspec, mask, gweights, estfun, fit_args):
    """Fit a PLADMM model to the groups in ``mask`` (``pladmm_mob_fit``)."""
    rows = np.flatnonzero(np.asarray(mask, float)[G.index - 1] > 0)
    orderings = wspec["orderings"][rows]
    w = np.asarray(gweights, float)[G.index - 1][rows]
    args = {k: v for k, v in fit_args.items() if k in ("rho", "maxit", "rtol", "start")}
    res = pladmm_fit(orderings, wspec["x"].to_numpy(), w, **args)
    out = dict(theta=res["coefficients"], ties=[1], objfun=-float(res["loglik"][-1]),
               converged=res["conv"], fit=res, rows=rows)
    if estfun:
        per = pladmm_estfun(res["tilde_pi"], wspec["x"].to_numpy(), orderings, w)
        ef = np.zeros((G.n_groups, per.shape[1]))
        np.add.at(ef, G.index[rows] - 1, per)
        out["estfun"] = ef[np.asarray(mask, float) > 0]
    return out


# ---------------------------------------------------------------------------
# tree structure
# ---------------------------------------------------------------------------
class Split:
    """A split of a node (``partysplit``)."""

    def __init__(self, varid, breaks=None, index=None):
        self.varid = varid
        self.breaks = breaks
        self.index = index

    def kidids(self, z):
        """Daughter node (1-based) of each observation; NaN when missing."""
        if self.breaks is not None:
            v = np.asarray(z, dtype=float)
            out = np.where(v <= self.breaks, 1.0, 2.0)
            out[np.isnan(v)] = np.nan
            return out
        codes = z
        out = np.full(len(codes), np.nan)
        for k, c in enumerate(codes):
            if c is None or (isinstance(c, float) and np.isnan(c)):
                continue
            if c in self.index and not np.isnan(self.index[c]):
                out[k] = self.index[c]
        return out


class Node:
    def __init__(self, id, info, split=None, kids=None):
        self.id = id
        self.info = info
        self.split = split
        self.kids = kids or []

    @property
    def terminal(self):
        return not self.kids

    def walk(self):
        yield self
        for k in self.kids:
            yield from k.walk()


def _parse_formula(formula, data):
    if "~" not in formula:
        raise ValueError("formula must have the form 'G ~ x1 + x2'")
    lhs, rhs = [s.strip() for s in formula.split("~", 1)]
    rhs_terms = [t.strip() for t in rhs.split("+")]
    if "." in rhs_terms:
        cols = [c for c in data.columns if c != lhs]
        rhs_terms = [t for t in rhs_terms if t != "."] + [c for c in cols if c not in rhs_terms]
    return lhs, [t for t in rhs_terms if t]


def _is_factor(s):
    return (isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object
            or pd.api.types.is_string_dtype(s.dtype))


def _as_factor(s):
    """A pandas column as an R-like factor: Categorical with sorted levels."""
    if isinstance(s.dtype, pd.CategoricalDtype):
        return s
    vals = sorted(pd.unique(s.dropna()), key=lambda v: (str(type(v)), v))
    return pd.Categorical(s, categories=vals)


def pltree(formula, data, worth=None, na_action="omit", cluster=None, ref=None,
           weights=None, npseudo=0.5, normal=None, gamma=None, alpha=0.05,
           bonferroni=True, minsize=None, maxdepth=math.inf, mtry=math.inf, trim=0.1,
           breakties=False, parm=None, dfsplit=True, prune=None, restart=True,
           verbose=False, caseweights=True, terminal="object", inner=None, model=True,
           numsplit="left", catsplit="binary", vcov="opg", ordinal="chisq",
           seed=None, **kwargs):
    """Fit a Plackett-Luce tree (``pltree`` in R).

    Parameters
    ----------
    formula : str
        ``"G ~ x1 + x2"`` or ``"G ~ ."``, where ``G`` names a column of
        ``data`` holding grouped rankings (``data.assign(G=G)``) and the
        right-hand side names the partitioning variables.
    data : DataFrame, or a list of two DataFrames with ``worth``
        One row per group (ranker), with the grouped rankings and the
        covariates. Text and categorical columns are factors; ordered
        categoricals are ordered factors. With ``worth``, a list of this
        data frame and a data frame of item covariates, one row per item.
    worth : str, optional
        One-sided formula for the log-worth of the items, such as
        ``"~ acetic + gluconic"``. Each node then holds a model fitted by
        :func:`pladmm`, and ``rho``, ``maxit`` and ``rtol`` pass to it.
    weights : array-like, optional
        Weight per group.
    ref : int or str, optional
        Reference item for the node coefficients. The first item by default.
    npseudo, normal :
        Passed to :func:`PlackettLuce` in each node.
    parm : list of str or int, optional
        Parameters whose instability is tested for a split, by name (items
        other than ``ref``, or tie parameters such as ``"tie2"``) or by
        1-based position in the estimating functions, as
        ``mob_control(parm = )``. All parameters are still estimated in
        every node. Names need an item model; with ``worth`` give positions.
    alpha, bonferroni, minsize, maxdepth, trim, ... :
        Control parameters, as in ``partykit::mob_control``.
    seed : int, optional
        Seed for assigning observations with a missing split variable in
        ``predict``.

    Returns
    -------
    PLTree
    """
    features = None
    if worth is not None:
        if isinstance(data, pd.DataFrame) or len(data) != 2:
            raise ValueError("`data` should be a list of two data frames")
        data, features = data[0], data[1]
    if "adherence" in kwargs:
        raise ValueError("adherence can not be fixed in a Plackett-Luce tree")
    if gamma is not None and gamma is not False:
        # adherence estimated in each node, as plfit(gamma = ) in R
        kwargs["gamma"] = gamma
    control = mob_control(alpha=alpha, bonferroni=bonferroni, minsize=minsize,
                         maxdepth=maxdepth, mtry=mtry, trim=trim, breakties=breakties,
                         parm=parm, dfsplit=dfsplit, prune=prune, restart=restart,
                         verbose=verbose, caseweights=caseweights, terminal=terminal,
                         inner=inner, model=model, numsplit=numsplit, catsplit=catsplit,
                         vcov=vcov, ordinal=ordinal)
    lhs, zvars = _parse_formula(formula, data)
    data = data.reset_index(drop=True)
    resp = data[lhs]
    G = GroupedRankings.from_column(resp) if not isinstance(resp, GroupedRankings) else resp
    Z = data[zvars].copy()
    w = np.ones(len(data)) if weights is None else np.asarray(weights, dtype=float)
    # na.omit: drop groups with missing covariates or no rankings
    keep = ~Z.isna().any(axis=1).to_numpy() & ~G.is_na()
    na_rows = np.flatnonzero(~keep)
    if not keep.all():
        G = G[np.flatnonzero(keep)]
        Z = Z[keep].reset_index(drop=True)
        w = w[keep]
    G = na_omit(G)
    for c in Z.columns:
        if _is_factor(Z[c]):
            Z[c] = _as_factor(Z[c])
        elif Z[c].dtype == bool:
            Z[c] = Z[c].astype(float)
    wspec = None
    if worth is not None:
        wspec = model_spec(worth, features, contrasts=kwargs.pop("contrasts", None),
                           items=G.items)
        wspec["orderings"] = convert_to_orderings(G.rankings)
        if "n_iter" in kwargs:
            kwargs["maxit"] = kwargs.pop("n_iter")
    mob = _MOB(G, Z, w, control, ref=1 if ref is None else ref, npseudo=npseudo,
               normal=normal, fit_args=kwargs)
    mob.worth = wspec
    _check_parm(control["parm"], list(G.items), mob.ref, wspec is not None)
    tree = mob.run()
    out = PLTree(tree, G, Z, w, control, formula, lhs, zvars,
                 ref=1 if ref is None else ref, npseudo=npseudo, normal=normal,
                 fit_args=kwargs, na_rows=na_rows, seed=seed)
    out.worth = wspec
    return out


def _check_parm(parm, items, ref, has_worth):
    """Refuse a parm that names no estimated parameter, before the tree
    grows: errors inside the instability tests only stop a node."""
    if parm is None:
        return
    if isinstance(parm, (str, int, np.integer)):
        parm = [parm]
    names = None
    if not has_worth:
        drop = set(_ref_index(ref, items)) if ref is not None else set()
        names = [it for i, it in enumerate(items) if i not in drop]
    for p in parm:
        if isinstance(p, str):
            if has_worth:
                raise NotImplementedError(
                    "parm by name is not available with a worth formula; give positions")
            if p not in names and not re.fullmatch(r"tie\d+", p):
                raise ValueError(f"parm '{p}' is not a parameter of the node model "
                                 "(the reference item has no estimating function)")
        elif int(p) < 1:
            raise ValueError("parm positions start at 1")


class _MOB:
    def __init__(self, G, Z, w, control, ref, npseudo, normal, fit_args):
        self.G = G
        self.Z = Z
        self.w = w
        self.control = control
        self.ref = ref
        self.npseudo = npseudo
        self.normal = normal
        self.fit_args = fit_args
        self.nd = _NodeData(G)
        self.minsize = control["minsize"]
        if self.minsize is not None:
            self.minsize = int(self.minsize)
        self.depth = 1

    def w2n(self, w):
        return w.sum() if self.control["caseweights"] else (w > 0).sum()

    def fit(self, mask, estfun=False, start=None):
        if getattr(self, "worth", None) is not None:
            return _pladmm_node_fit(self.G, self.worth, mask, self.w, estfun, self.fit_args)
        if self.normal is not None:
            raise NotImplementedError("normal priors in trees are not ported yet")
        if self.fit_args.get("gamma") is not None:
            return _model_node_fit(self.G, mask, self.w, self.npseudo, self.ref, estfun,
                                   self.fit_args)
        return _fast_fit(self.nd, mask.astype(float), self.w, self.npseudo, start=start,
                         ref=self.ref, estfun=estfun)

    # -- parameter instability tests ---------------------------------------
    def _names(self, mod):
        """Column names of the estimating functions: the items without the
        reference, then the tie parameters, as colnames(estfun) in R."""
        if getattr(self, "worth", None) is not None:
            return None
        items = list(self.nd.items)
        if self.ref is not None:
            drop = set(_ref_index(self.ref, items))
            items = [it for i, it in enumerate(items) if i not in drop]
        return items + [f"tie{d}" for d in list(mod["ties"])[1:]]

    def _parm_index(self, parm, ncol):
        """0-based columns of ``parm``, given by names or 1-based positions
        (``process[, control$parm]`` in partykit)."""
        if isinstance(parm, (str, int, np.integer)):
            parm = [parm]
        names = getattr(self, "_estfun_names", None)
        out = []
        for p in parm:
            if isinstance(p, str):
                if names is None:
                    raise NotImplementedError(
                        "parm by name is not available with a worth formula; give positions")
                if p not in names:
                    raise ValueError(f"parm '{p}' is not a parameter of the node model "
                                     "(the reference item has no estimating function)")
                out.append(names.index(p))
            else:
                p = int(p)
                if not 1 <= p <= ncol:
                    raise ValueError("parm position out of range")
                out.append(p - 1)
        return out

    def fluctests(self, estfun, z, weights):
        c = self.control
        m = z.shape[1]
        pval = np.full(m, np.nan)
        stat = np.zeros(m)
        ww0 = weights > 0
        process = estfun[ww0]
        z = z[ww0].reset_index(drop=True)
        weights = weights[ww0]
        k = process.shape[1]
        n = process.shape[0]
        nobs = weights.sum() if (c["caseweights"] and np.any(weights != 1)) else n
        process = process / math.sqrt(nobs)
        pw = process / np.sqrt(weights)[:, None] if c["caseweights"] else process
        meat = pw.T @ pw
        L = np.linalg.cholesky(meat)  # raises LinAlgError when singular
        inv = np.linalg.inv(L).T @ np.linalg.inv(L)
        ev, V = np.linalg.eigh(inv)
        if np.any(ev < 0):
            raise np.linalg.LinAlgError("Matrix is not positive semidefinite")
        J12 = V @ np.diag(np.sqrt(ev)) @ V.T
        process = process @ J12.T
        # select the parameters to test, after decorrelation, as partykit does
        if c["parm"] is not None:
            process = process[:, self._parm_index(c["parm"], process.shape[1])]
            k = process.shape[1]
        frm = c["trim"] if c["trim"] > 1 else math.ceil(nobs * c["trim"])
        frm = max(frm, self.minsize)
        to = nobs - frm
        lam = ((nobs - frm) * to) / (frm * (nobs - to)) if frm * (nobs - to) else np.inf
        for i, col in enumerate(z.columns):
            zi = z[col]
            if zi.nunique(dropna=False) < 2:
                continue
            if isinstance(zi.dtype, pd.CategoricalDtype):
                codes = zi.cat.codes.to_numpy()
                levels = np.unique(codes)
                if len(levels) < 2:
                    stat[i] = 0
                    pval[i] = np.nan
                    continue
                segw = np.array([weights[codes == l].sum() if c["caseweights"]
                                 else (codes == l).sum() for l in levels]) / nobs
                s = 0.0
                for j in range(k):
                    sums = np.array([process[codes == l, j].sum() for l in levels])
                    s += (sums ** 2 / segw).sum()
                stat[i] = s
                pval[i] = stats.chi2.logsf(s, k * (len(levels) - 1))
            else:
                v = zi.to_numpy(dtype=float)
                if c["breakties"]:
                    mm = np.unique(v)
                    mm = np.min(np.diff(mm)) / 10 if len(mm) > 1 else 1
                    v = v + np.random.uniform(-mm, mm, len(v))
                oi = np.argsort(v, kind="stable")
                proci = np.cumsum(process[oi], axis=0)
                tt0 = np.cumsum(weights[oi]) if (c["caseweights"] and np.any(weights != 1)) \
                    else np.arange(1, n + 1)
                ft = (tt0 >= frm) & (tt0 <= to)
                if ft.sum() > 0:
                    xx = (proci ** 2).sum(axis=1)[ft]
                    tt = tt0[ft] / nobs
                    stat[i] = np.max(xx / (tt * (1 - tt)))
                    pval[i] = _logp_suplm(stat[i], k, lam)
                else:
                    stat[i] = 0
                    pval[i] = np.nan
        best = None if np.all(np.isnan(pval)) else int(np.nanargmin(pval))
        return dict(pval=np.exp(pval), stat=stat, best=best)

    # -- split search ------------------------------------------------------
    def findsplit(self, mask, zsel, start):
        c = self.control
        w = self.w * mask
        minsize = self.minsize
        if 0.5 < minsize < 1:
            minsize = 1 - minsize
        if minsize < 0.5:
            minsize = math.ceil(self.w2n(w) * minsize)
        idx = np.flatnonzero(mask)
        if not isinstance(zsel.dtype, pd.CategoricalDtype):
            v = zsel.to_numpy(dtype=float)
            uz = np.unique(v[idx])
            dev = np.full(len(uz), np.inf)
            for i, u in enumerate(uz):
                zs = np.zeros(len(mask), dtype=bool)
                zs[idx] = v[idx] <= u
                zr = mask.astype(bool) & ~zs
                if self.w2n(self.w[zs]) < minsize or self.w2n(self.w[zr]) < minsize:
                    continue
                fl = self.fit(zs, start=start)
                fr = self.fit(zr, start=start)
                dev[i] = fl["objfun"] + fr["objfun"]
            if not np.any(np.isfinite(dev)):
                return None
            b = int(np.argmin(dev))
            brk = float(np.mean(uz[b:b + 2])) if c["numsplit"] == "center" else float(uz[b])
            return Split(None, breaks=brk)
        # factors
        cat = zsel
        olevels = list(cat.cat.categories)
        sub = cat.iloc[idx]
        levels = [l for l in olevels if (sub == l).any()]
        ordered = cat.cat.ordered
        if not ordered and c["catsplit"] == "multiway":
            return Split(None, index={l: k + 1 for k, l in enumerate(levels)})
        nl = len(levels)
        if ordered:
            al = [[j <= i for j in range(nl)] for i in range(nl - 1)]
        else:
            mi = 2 ** (nl - 1) - 1
            al = []
            for i in range(1, mi + 1):
                ii, row = i, []
                for _ in range(nl):
                    row.append(bool(ii % 2))
                    ii //= 2
                al.append(row)
        dev = np.full(len(al), np.inf)
        values = cat.to_numpy()
        for r, row in enumerate(al):
            chosen = {levels[j] for j in range(nl) if row[j]}
            zs = np.zeros(len(mask), dtype=bool)
            zs[idx] = [v in chosen for v in values[idx]]
            zr = mask.astype(bool) & ~zs
            if self.w2n(self.w[zs]) < minsize or self.w2n(self.w[zr]) < minsize:
                continue
            if len(al) == 1:
                dev[r] = 1
                continue
            fl = self.fit(zs, start=start)
            fr = self.fit(zr, start=start)
            dev[r] = fl["objfun"] + fr["objfun"]
        if not np.any(np.isfinite(dev)):
            return None
        b = int(np.argmin(dev))
        if ordered:
            return Split(None, breaks=None, index={
                l: (1 if olevels.index(l) <= olevels.index(levels[b]) else 2) for l in olevels})
        index = {}
        for l in olevels:
            if l in levels:
                # R: ix[colnames(al)] <- !al[best, ]; ix + 1, so the chosen
                # levels go to the first daughter node
                index[l] = 1 if al[b][levels.index(l)] else 2
            else:
                index[l] = np.nan
        return Split(None, index=index)

    # -- recursion ---------------------------------------------------------
    def grow(self, id, mask):
        c = self.control
        w = self.w * mask
        mod = self.fit(mask.astype(bool), estfun=True)
        info = dict(theta=mod["theta"], ties=mod["ties"], objfun=mod["objfun"],
                    nobs=self.w2n(w), p_value=None, test=None, mask=mask.copy())
        if self.minsize is None:
            if getattr(self, "worth", None) is not None:
                ncoef = self.worth["x"].shape[1]
            else:
                ncoef = self.nd.design.n_items + len(mod["ties"]) - 1
            self.minsize = int(math.ceil(10 * ncoef / 1))
        terminal = False
        if self.w2n(w) < 2 * self.minsize:
            terminal = True
        if self.depth >= c["maxdepth"]:
            terminal = True
        if terminal:
            return Node(id, info)
        self._estfun_names = self._names(mod)
        try:
            test = self.fluctests(mod["estfun"], self.Z[mask.astype(bool)], self.w[mask.astype(bool)])
        except (np.linalg.LinAlgError, ValueError, ZeroDivisionError):
            test = None
        if test is not None:
            p = test["pval"]
            if c["bonferroni"]:
                m = np.sum(~np.isnan(p))
                p1 = np.minimum(1, m * p)
                with np.errstate(invalid="ignore"):
                    p2 = 1 - (1 - p) ** m
                p = np.where(~np.isnan(p) & (p > 0.001), p2, p1)
            best = test["best"]
            terminal = best is None or p[best] > c["alpha"]
            info["p_value"] = None if best is None else float(p[best])
            info["test"] = pd.DataFrame([test["stat"], p], index=["statistic", "p.value"],
                                        columns=self.Z.columns)
        else:
            terminal = True
        if terminal:
            return Node(id, info)
        zsel = self.Z.iloc[:, best]
        sp = self.findsplit(mask, zsel, start=None)
        if sp is None:
            return Node(id, info)
        sp.varid = best
        col = self.Z.columns[best]
        kid = np.full(len(mask), np.nan)
        idx = np.flatnonzero(mask)
        kid[idx] = sp.kidids(self.Z[col].to_numpy()[idx] if sp.breaks is not None
                             else list(self.Z[col].to_numpy()[idx]))
        self.depth += 1
        kids = []
        myid = id
        for kk in range(1, int(np.nanmax(kid)) + 1):
            nxt = (kid == kk)
            if kk > 1:
                myid = max(n.id for n in kids[-1].walk())
            kids.append(self.grow(myid + 1, nxt.astype(float)))
        self.depth -= 1
        return Node(id, info, split=sp, kids=kids)

    def run(self):
        root = self.grow(1, np.ones(self.G.n_groups))
        if self.control["prune"] is not None:
            root = self._prune(root)
        return root

    def _prune(self, root):
        rule = self.control["prune"]
        n = self.w2n(self.w)
        if isinstance(rule, str):
            r = rule.lower()
            if r == "aic":
                rule = lambda objfun, df, nobs: 2 * objfun[0] + 2 * df[0] < 2 * objfun[1] + 2 * df[1]
            elif r == "bic":
                rule = lambda objfun, df, nobs: (2 * objfun[0] + math.log(n) * df[0]
                                                 < 2 * objfun[1] + math.log(n) * df[1])
            else:
                return root
        npar = self.nd.design.n_items + len(root.info["ties"]) - 1

        def prune(node):
            if node.terminal:
                return node
            node.kids = [prune(k) for k in node.kids]
            if all(k.terminal for k in node.kids):
                of = (node.info["objfun"], sum(k.info["objfun"] for k in node.kids))
                df = (npar, len(node.kids) * npar + int(self.control["dfsplit"]))
                if rule(objfun=of, df=df, nobs=(node.info["nobs"], n)):
                    node.kids = []
                    node.split = None
            return node

        root = prune(root)
        # renumber depth-first
        for k, nd in enumerate(root.walk(), start=1):
            nd.id = k
        return root


# ---------------------------------------------------------------------------
# fitted tree
# ---------------------------------------------------------------------------
class PLTree:
    """A fitted Plackett-Luce tree (class ``pltree`` in R)."""

    def __init__(self, root, G, Z, w, control, formula, response, zvars, ref, npseudo,
                 normal, fit_args, na_rows, seed=None):
        self.root = root
        self.G = G
        self.data = Z
        self.weights = w
        self.control = control
        self.formula = formula
        self.response = response
        self.zvars = zvars
        self.ref = ref
        self.npseudo = npseudo
        self.normal = normal
        self.fit_args = fit_args
        self.na_action = na_rows
        self._models = {}
        self.worth = None
        self._rng = np.random.default_rng(seed)

    # -- structure --------------------------------------------------------
    def nodes(self):
        return list(self.root.walk())

    def node(self, id):
        for n in self.root.walk():
            if n.id == id:
                return n
        raise KeyError(f"no node {id}")

    def nodeids(self, terminal=False):
        """Node ids, all or terminal only (``partykit::nodeids``)."""
        return [n.id for n in self.root.walk() if (n.terminal or not terminal)]

    def __len__(self):
        return len(self.nodes())

    def width(self):
        return len(self.nodeids(terminal=True))

    def depth(self):
        def d(n):
            return 0 if n.terminal else 1 + max(d(k) for k in n.kids)
        return d(self.root)

    def model(self, id):
        """The PlackettLuce model fitted in a node (``info_node(...)$object``)."""
        if id not in self._models:
            nd = self.node(id)
            mask = nd.info["mask"].astype(bool)
            if self.worth is not None:
                f = _pladmm_node_fit(self.G, self.worth, mask, self.weights, False,
                                     self.fit_args)
                self._models[id] = PLADMM(f["fit"], self.worth, self.worth["orderings"][f["rows"]],
                                          self.weights[self.G.index - 1][f["rows"]],
                                          self.G.items, call="pladmm_mob_fit")
                return self._models[id]
            sub = self.G[np.flatnonzero(mask)]
            self._models[id] = PlackettLuce(sub, weights=self.weights[mask], na_action=None,
                                            npseudo=self.npseudo, normal=self.normal,
                                            **self.fit_args)
        return self._models[id]

    def info(self, id):
        """Information stored in a node: coefficients, objective function,
        number of observations, p-value and instability tests."""
        nd = self.node(id)
        out = dict(nd.info)
        out["coefficients"] = self._coef(self.model(id))
        out["object"] = self.model(id)
        return out

    # -- summaries --------------------------------------------------------
    def coef(self, node=None, drop=True, **kwargs):
        """Coefficients per terminal node (``coef.pltree``)."""
        ids = self.nodeids(terminal=True) if node is None else list(np.atleast_1d(node))
        rows = [self._coef(self.model(i), **kwargs) for i in ids]
        df = pd.DataFrame([r.to_numpy() for r in rows], index=ids, columns=rows[0].index)
        if drop and len(ids) == 1:
            return df.iloc[0]
        return df

    def _coef(self, m, **kwargs):
        if isinstance(m, PLADMM):
            return m.coef()
        kwargs.setdefault("ref", self.ref)
        return m.coef(**kwargs)

    def itempar(self, node=None, **kwargs):
        """Item parameters per terminal node (``itempar.pltree``).

        Worths sum to one in each node by default.
        """
        ids = self.nodeids(terminal=True) if node is None else list(np.atleast_1d(node))
        rows = [self.model(i).itempar(vcov=False, **kwargs) for i in ids]
        return pd.DataFrame([r.to_numpy() for r in rows], index=[str(i) for i in ids],
                            columns=rows[0].index)

    def vcov(self, node=None, **kwargs):
        """Covariance matrix per terminal node (``vcov.pltree``)."""
        ids = self.nodeids(terminal=True) if node is None else list(np.atleast_1d(node))
        return {i: self.model(i).vcov(**kwargs) for i in ids}

    def logLik(self, dfsplit=None):
        from .model import LogLik

        if dfsplit is None:
            dfsplit = self.control["dfsplit"]
        ids = self.nodeids(terminal=True)
        ll = sum(float(self.model(i).logLik()) for i in ids)
        df = sum(self.model(i).rank for i in ids) + int(dfsplit) * (len(self) - len(ids))
        return LogLik(ll, df=df, nobs=self.nobs())

    def nobs(self):
        return float(self.weights.sum())

    def AIC(self, newdata=None, k=2):
        """AIC of the tree, or of the tree applied to new data (``AIC.pltree``)."""
        ll = self.logLik()
        if newdata is None:
            return -2 * float(ll) + k * ll.df
        features = None
        if self.worth is not None:
            if isinstance(newdata, pd.DataFrame) or len(newdata) != 2:
                raise ValueError("`newdata` should be a list of two data frames")
            newdata, features = newdata
        lhs, _ = _parse_formula(self.formula, newdata)
        if lhs not in newdata.columns:
            raise ValueError("`newdata` must include response")
        nd = newdata.reset_index(drop=True)
        Gn = GroupedRankings.from_column(nd[lhs])
        node = self.predict(nd if features is None else [nd, features],
                            type="node").astype(int).to_numpy()
        LL = 0.0
        for i in self.nodeids(terminal=True):
            sel = np.flatnonzero(node == i)
            if not len(sel):
                continue
            m = self.model(i)
            sub = Gn[sel]
            if self.worth is not None:
                X = model_spec(self.worth["formula"], features, contrasts=self.worth["contrasts"],
                               items=Gn.items, xlevels=self.worth["xlevels"])["x"].to_numpy()
                ords = convert_to_orderings(sub.rankings)
                LL += objective(np.exp(X @ m.coefficients.to_numpy()), ords,
                                np.ones(len(ords)))
                continue
            # coefficients fixed to get the log-likelihood; suppress the
            # warning due to fixing maxit, as R does
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = PlackettLuce(sub, start=m.coef(log=False), maxit=0, na_action="omit",
                                   npseudo=self.npseudo)
            LL += fit.loglik
        return -2 * LL + 2 * ll.df

    def deviance(self):
        return -2 * float(self.logLik())

    def _node_of(self, Z):
        out = np.zeros(len(Z), dtype=int)
        for r in range(len(Z)):
            nd = self.root
            while not nd.terminal:
                col = self.data.columns[nd.split.varid]
                v = Z[col].iloc[r]
                if isinstance(self.data[col].dtype, pd.CategoricalDtype) and nd.split.breaks is None:
                    k = nd.split.kidids([v])[0]
                else:
                    try:
                        k = nd.split.kidids(np.array([v], dtype=float))[0]
                    except (TypeError, ValueError):
                        k = np.nan
                if np.isnan(k):
                    sizes = np.array([kid.info["nobs"] for kid in nd.kids], dtype=float)
                    k = 1 + self._rng.choice(len(nd.kids), p=np.ones(len(nd.kids)) / len(nd.kids))
                nd = nd.kids[int(k) - 1]
            out[r] = nd.id
        return out

    def predict(self, newdata=None, type="itempar", **kwargs):
        """Predict from the tree (``predict.pltree``).

        Parameters
        ----------
        newdata : DataFrame, optional
            Covariates. Defaults to the data used to fit the tree.
        type : {"itempar", "rank", "best", "node"}
            Worths (summing to one), ranks of the items, the best item, or
            the terminal node.
        """
        worth_data = None
        if newdata is not None and self.worth is not None:
            if isinstance(newdata, pd.DataFrame) or len(newdata) != 2:
                raise ValueError("`newdata` should be a list of two data frames")
            newdata, worth_data = newdata
        Z = self.data if newdata is None else newdata.reset_index(drop=True)
        if newdata is not None:
            Z = Z.copy()
            for c in self.data.columns:
                if isinstance(self.data[c].dtype, pd.CategoricalDtype) and c in Z:
                    Z[c] = pd.Categorical(Z[c], categories=self.data[c].cat.categories,
                                          ordered=self.data[c].cat.ordered)
        node = self._node_of(Z)
        idx = [str(k + 1) for k in range(len(node))]
        if type == "node":
            return pd.Series([str(n) for n in node], index=idx)
        if worth_data is not None:
            ip = {i: self.model(i).predict(newdata=worth_data, type="itempar", **kwargs)
                  for i in set(node)}
        else:
            ip = {i: self.model(i).itempar(vcov=False, **kwargs) for i in set(node)}
        cols = list(next(iter(ip.values())).index)
        if type == "itempar":
            return pd.DataFrame([ip[n].to_numpy() for n in node], index=idx, columns=cols)
        if type == "rank":
            rk = {i: stats.rankdata(-ip[i].to_numpy()) for i in ip}
            return pd.DataFrame([rk[n] for n in node], index=idx, columns=cols)
        if type == "best":
            return pd.Series([ip[n].index[int(np.argmax(ip[n].to_numpy()))] for n in node],
                             index=idx)
        raise ValueError("type must be 'itempar', 'rank', 'best' or 'node'")

    def fitted(self, aggregate=True, free=True):
        """Fitted choice probabilities from each terminal node."""
        frames = []
        for i in self.nodeids(terminal=True):
            f = self.model(i).fitted(aggregate=aggregate, free=free)
            f["node"] = i
            frames.append(f)
        return pd.concat(frames, ignore_index=True)

    # -- printing ---------------------------------------------------------
    def _split_labels(self, node):
        sp = node.split
        col = self.data.columns[sp.varid]
        if sp.breaks is not None:
            b = f"{sp.breaks:.7g}"
            return [f"{col} <= {b}", f"{col} > {b}"]
        labs = []
        for k in range(1, len(node.kids) + 1):
            lv = [str(l) for l, v in sp.index.items() if v == k]
            labs.append(f"{col} in {', '.join(lv)}")
        return labs

    def node_rules(self):
        """Rule defining each terminal node, as a dict id -> text."""
        out = {}

        def rec(nd, path):
            if nd.terminal:
                out[nd.id] = " & ".join(path) if path else "root"
                return
            for k, lab in zip(nd.kids, self._split_labels(nd)):
                rec(k, path + [lab])

        rec(self.root, [])
        return out

    def __repr__(self):
        lines = ["Plackett-Luce tree", "", "Model formula:", self.formula, "",
                 "Fitted party:"]

        def coef_lines(nd, indent):
            cf = self._coef(self.model(nd.id))
            txt = cf.to_string().splitlines()
            return [indent + "    " + t for t in txt]

        def rec(nd, prefix, label):
            if nd.terminal:
                head = f"{prefix}[{nd.id}] {label}: n = {nd.info['nobs']:g}"
                lines.append(head)
                lines.extend(coef_lines(nd, prefix.replace("[", " ") + "|   " if prefix else "    "))
                return
            lines.append(f"{prefix}[{nd.id}] {label}")
            for k, lab in zip(nd.kids, self._split_labels(nd)):
                rec(k, ("|   " * (len(prefix) // 4 + 1)), lab)

        rec(self.root, "", "root")
        ids = self.nodeids(terminal=True)
        of = sum(float(self.model(i).logLik()) for i in ids)
        k = np.mean([len(self._coef(self.model(i))) for i in ids])
        lines += ["", f"Number of inner nodes:    {len(self) - len(ids)}",
                  f"Number of terminal nodes: {len(ids)}",
                  f"Number of parameters per node: {k:g}",
                  f"Objective function (negative log-likelihood): {-of:.7g}"]
        return "\n".join(lines)

    def plot(self, ref=None, ax=None, worth=True, **kwargs):
        """Worth of each item in each terminal node, with quasi standard
        error intervals, one panel per node."""
        import matplotlib.pyplot as plt

        ids = self.nodeids(terminal=True)
        if ax is None:
            fig, axes = plt.subplots(1, len(ids), sharey=True,
                                     figsize=(3.2 * len(ids), 0.35 * self.G.rankings.n_items + 1.5))
            axes = np.atleast_1d(axes)
        else:
            axes = np.atleast_1d(ax)
        rules = self.node_rules()
        for a, i in zip(axes, ids):
            m = self.model(i)
            ip = m.itempar(ref=ref, log=not worth)
            if isinstance(m, PLADMM):
                err = np.sqrt(np.diag(m.itempar(ref=ref, log=True).vcov.to_numpy()))
            else:
                err = m.qvcalc(ref=1).qvframe["quasiSE"].to_numpy()
            if worth:
                err = ip.to_numpy() * err
            y = np.arange(len(ip))
            a.errorbar(ip.to_numpy(), y, xerr=err, fmt="o", color="black", ms=4)
            a.set_yticks(y)
            a.set_yticklabels(ip.index)
            a.set_title(f"Node {i} (n = {self.node(i).info['nobs']:g})\n{rules[i]}", fontsize=8)
        return axes


def nodeids(tree, terminal=False):
    """Node ids of a tree (``partykit::nodeids``)."""
    return tree.nodeids(terminal=terminal)


def node_rules(tree):
    return tree.node_rules()
