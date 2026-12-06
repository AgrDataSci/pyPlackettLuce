"""Port of tests/testthat/test-adherence.R, with the adherence cases of
test-ties.R, test-estfun.R, test-vcov.R and test-pltree.R.

With fixed adherence the fit follows R exactly. With adherence estimated
under a gamma prior, R alternates optim() fits that stop early; the port
reaches the joint posterior mode 10 to 100 times more closely, so it is
compared with R at R's optimiser error and with the mode at 1e-4. vcov()
is checked at R's own estimates, where it equals R to 1e-12.
"""
import copy
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

from pyplackettluce import (PlackettLuce, as_rankings, coef, complete, decode, estfun, group,
                            logLik, pltree, rbind, vcov)
from pyplackettluce.datasets import beans

ITEMS = ["apple", "banana", "orange", "pear"]
RT = as_rankings(np.array([[1, 2, 3, 0], [0, 1, 2, 3], [2, 1, 0, 3], [1, 2, 3, 0],
                           [2, 0, 1, 3], [1, 0, 3, 2], [1, 2, 0, 0], [0, 1, 2, 0]]), items=ITEMS)
RF = as_rankings(np.array([[1, 2, 0, 0], [4, 1, 2, 3], [2, 1, 1, 1], [1, 2, 3, 0],
                           [2, 1, 1, 0], [1, 0, 3, 2]]), items=ITEMS)
R2T = as_rankings(np.array([[1, 2, 0, 0], [4, 1, 2, 3], [2, 1, 1, 0], [1, 2, 3, 0],
                            [2, 1, 3, 0], [1, 0, 3, 2], [1, 1, 1, 1]]), items=ITEMS)
ADH8 = np.linspace(0.75, 1.25, 8)
ALPHA8 = np.linspace(0.25, 0.75, 4)
ADH6 = np.linspace(0.75, 1.25, 6)
START6 = np.r_[ALPHA8, np.linspace(0.5, 1.5, 2)]
PRIOR4 = {"mu": np.array([-0.05, -0.05, -2, -3]),
          "Sigma": np.array([[1, 0.5, 0.1, -0.5], [0.5, 1.1, 0.1, 0.1],
                             [0.1, 0.1, 1.2, 0.2], [-0.5, 0.1, 0.2, 1.3]])}
G10 = {"shape": 10, "rate": 10}
G100 = {"shape": 100, "rate": 100}


@pytest.fixture(scope="module")
def A(ref):
    return ref["adherence"]


def fit(*args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return PlackettLuce(*args, **kwargs)


def r_scale(c, N=4):
    c = np.asarray(c, float).copy()
    c[:N] = c[:N] / c[0]
    return c


def joint_mode(m, prior=None):
    """The posterior mode, maximised jointly over log-worths, log tie
    parameters and log-adherence, independently of the alternating fit."""
    fd = m._adherence_fd(npseudo=m.npseudo)
    N, T, M = m.n_items, len(m.ties) - 1, fd.M
    wa = np.bincount(m.ranker - 1, weights=m.weights, minlength=len(m.adherence))
    sh, rt = m.gamma["shape"], m.gamma["rate"]
    if m.npseudo > 0:
        free = np.r_[0:N, M:M + T]
    elif prior is not None:
        free = np.arange(M + T)
    else:
        free = np.r_[1:N, M:M + T]
    th0 = np.zeros(M + T)
    th0[:N] = np.log(m.coefficients.to_numpy()[:N])
    th0[M:] = np.log(m.coefficients.to_numpy()[N:])

    def f(x):
        t = th0.copy()
        t[free] = x[:len(free)]
        u = x[len(free):]
        a = np.exp(u)
        ll, g, gu = fd.loglik_grad_adherence(t, a)
        val = ll + np.sum(wa * ((sh - 1) * u - rt * a))
        gt = g[free]
        if prior is not None:
            Kinv = np.linalg.inv(prior["Sigma"])
            diff = t[:N] - prior["mu"]
            val -= 0.5 * diff @ Kinv @ diff
            gg = np.zeros(M + T)
            gg[:N] = -Kinv @ diff
            gt = gt + gg[free]
        return -val, -np.r_[gt, gu + wa * ((sh - 1) - rt * a)]

    o = minimize(f, np.r_[th0[free], np.log(m.adherence)], jac=True, method="BFGS",
                 options={"gtol": 1e-11, "maxiter": 10000})
    t = th0.copy()
    t[free] = o.x[:len(free)]
    return r_scale(np.r_[np.exp(t[:N]), np.exp(t[M:])], N), np.exp(o.x[len(free):]), -o.fun


# fixed adherence ---------------------------------------------------------
def test_loglik_with_fixed_adherence_matches_r(A):
    # agRank comparison of R: no iterations, log-likelihood only
    normal = {"mu": np.log(ALPHA8), "Sigma": np.diag([1e6] * 4)}
    m0 = fit(RT, npseudo=0, maxit=0, adherence=ADH8, start=ALPHA8, normal=normal)
    assert float(logLik(m0)) == pytest.approx(A["fixed0"]["loglik"], rel=1e-12)
    m1 = fit(RT, npseudo=0, adherence=ADH8, start=ALPHA8, normal=normal)
    assert m1.logposterior == pytest.approx(A["fixed1"]["logposterior"], rel=1e-8)
    m2 = fit(RT, npseudo=0, adherence=ADH8, start=ALPHA8, normal=normal, method="L-BFGS")
    assert m2.logposterior == pytest.approx(A["fixed1"]["logposterior"], rel=1e-8)


@pytest.mark.parametrize("key,kw", [("est_fixed", {}),
                                    ("est_fixed_w", {"weights": [2, 7, 3, 4, 10, 5]})])
def test_iterative_scaling_with_fixed_adherence_follows_r(A, key, kw):
    m = fit(RF, npseudo=0, adherence=ADH6, start=START6, **kw)
    r = A[key]
    assert m.iter == r["iter"]
    assert np.allclose(coef(m, log=False), r["coef"], atol=1e-12)
    assert m.loglik == pytest.approx(r["loglik"], rel=1e-12)
    assert m.df_residual == r["df_residual"]
    assert np.allclose(estfun(m, ref=None), r["estfun"], atol=1e-12)


def test_estfun_with_fixed_adherence_sums_to_the_score(A):
    m = fit(RF, npseudo=0, adherence=ADH6, start=START6)
    assert np.allclose(estfun(m), A["est_fixed"]["estfun_ref1"], atol=1e-12)
    fd = m._adherence_fd()
    g = fd.loglik_grad(np.r_[m._lam(), m._ld()])[1]
    assert np.allclose(estfun(m, ref=None).sum().to_numpy(), g, atol=1e-10)


def beans_rankings():
    b = beans()
    b["middle"] = complete(b[["best", "worst"]], items=["A", "B", "C"])
    o3 = decode(b[["best", "middle", "worst"]],
                items=b[["variety_a", "variety_b", "variety_c"]], code=["A", "B", "C"])
    oc = pd.concat([b["var_a"], b["var_b"], b["var_c"]]).to_numpy()
    tv = pd.concat([b["variety_a"], b["variety_b"], b["variety_c"]]).to_numpy()
    o2 = pd.DataFrame({"Winner": np.where(oc == "Worse", "Local", tv),
                       "Loser": np.where(oc == "Worse", tv, "Local")})
    R = rbind(as_rankings(o3, input="orderings"), as_rankings(o2, input="orderings"))
    return b, R, group(R, index=np.tile(np.arange(1, len(b) + 1), 4))


def test_fixed_adherence_works_for_grouped_rankings_beans(A):
    b, R, G = beans_rankings()
    n = len(b)
    # adherence of 1 is the model without adherence
    m1 = fit(G)
    m2 = fit(G, adherence=np.ones(n))
    assert np.allclose(coef(m1), coef(m2), atol=1e-10)
    assert m1.loglik == pytest.approx(m2.loglik, rel=1e-12)
    # adherence per ranker equals adherence per ranking, replicated
    ra = np.linspace(0.75, 1.25, n)
    m3 = fit(R, adherence=np.tile(ra, 4))
    m4 = fit(G, adherence=ra)
    assert np.allclose(coef(m3), coef(m4), atol=1e-10)
    assert m3.loglik == pytest.approx(m4.loglik, rel=1e-12)
    assert np.allclose(coef(m4, log=False), A["beans_fixed"]["coef"], atol=1e-10)
    assert m4.loglik == pytest.approx(A["beans_fixed"]["loglik"], rel=1e-12)


# estimated adherence -----------------------------------------------------
GAMMA_FITS = {
    "g10": lambda: fit(RT, npseudo=0, gamma=G10),
    "g100p": lambda: fit(RT, gamma=G100),
    "gties": lambda: fit(R2T, npseudo=0, gamma=G100),
    "vc_g": lambda: fit(RF, npseudo=0, method="BFGS", gamma=G100),
    "vc_g50": lambda: fit(RF, npseudo=0, method="BFGS", weights=np.full(6, 50), gamma=G100),
    "vc_gG": lambda: fit(group(RF, index=[1, 2, 3, 3, 4, 4]), npseudo=0, method="BFGS",
                         gamma=G100),
    "vc_both": lambda: fit(group(RF, index=[1, 2, 3, 3, 4, 4]), npseudo=0, method="BFGS",
                           normal=PRIOR4, gamma=G100),
}


@pytest.mark.parametrize("key", list(GAMMA_FITS))
def test_estimated_adherence_reaches_the_posterior_mode(A, key):
    m = GAMMA_FITS[key]()
    cf, adh, logp = joint_mode(m, PRIOR4 if key == "vc_both" else None)
    assert np.allclose(r_scale(coef(m, log=False)), cf, atol=1e-4)
    assert np.allclose(m.adherence, adh, atol=2e-4)
    r = A[key]
    # R stops its alternating optim() fits earlier (up to 2.4e-3 from the
    # mode in these examples)
    assert np.allclose(r_scale(coef(m, log=False)), r_scale(r["coef"]), atol=5e-3)
    assert np.allclose(m.adherence, r["adherence"], atol=5e-3)
    assert m.logposterior == pytest.approx(r["logposterior"], abs=1e-2)
    assert m.conv == 0
    assert m.null_loglik == pytest.approx(r["null_loglik"], rel=1e-12)
    assert m.df_residual == r["df_residual"] and m.rank == r["rank"]


def test_estimated_adherence_works_for_grouped_rankings():
    # each ranking a separate group gives the same fit
    m1 = fit(RT, npseudo=0, gamma=G10)
    m2 = fit(group(RT, np.arange(1, 9)), npseudo=0, gamma=G10)
    assert np.allclose(coef(m1), coef(m2), atol=1e-12)
    assert np.allclose(m1.adherence[m1.ranker - 1], m2.adherence[m2.ranker - 1], atol=1e-12)
    # fixing adherence at the estimate gives the same worths
    m3 = fit(RT, npseudo=0, start=coef(m1), method="BFGS", adherence=m1.adherence)
    assert np.allclose(coef(m1), coef(m3), atol=1e-4)
    assert float(logLik(m1)) == pytest.approx(float(logLik(m3)), rel=1e-8)


def test_estimated_adherence_with_weights_equals_replicated_rankers():
    w = np.array([3, 2, 5, 4, 3, 7])
    m1 = fit(RF, npseudo=0, method="BFGS", weights=w, gamma=G10)
    Rrep = as_rankings(RF.matrix[np.repeat(np.arange(6), w)], items=ITEMS)
    m2 = fit(group(Rrep, index=np.repeat(np.arange(1, 7), w)), npseudo=0, method="BFGS",
             gamma=G10)
    # two separate BFGS runs: equal within the optimiser tolerance
    assert np.allclose(coef(m1), coef(m2), atol=1e-6)
    assert np.allclose(m1.adherence, m2.adherence, atol=1e-6)
    assert m1.loglik == pytest.approx(m2.loglik, rel=1e-7)


def test_default_prior_for_adherence():
    m1 = fit(RT, gamma=G10)
    m2 = fit(RT, gamma=True)
    assert np.allclose(coef(m1), coef(m2), atol=0)
    assert np.allclose(m1.adherence, m2.adherence, atol=0)


def test_check_on_prior_for_adherence():
    with pytest.warns(UserWarning, match="mean of adherence prior is not 1"):
        PlackettLuce(RT, gamma={"shape": 100, "rate": 10})


def test_prior_refuses_iterative_scaling_and_bad_adherence():
    with pytest.raises(ValueError, match="cannot be"):
        PlackettLuce(RT, gamma=G10, method="iterative scaling")
    with pytest.raises(ValueError):
        PlackettLuce(RT, adherence=np.ones(3))
    with pytest.raises(ValueError):
        PlackettLuce(RT, adherence=-np.ones(8))


def test_log_posterior_with_ties_and_a_missing_tie_order():
    # test-ties.R: the log-posterior from the alternating fit equals the
    # log-likelihood with the estimated adherence plus the gamma prior
    m = fit(R2T, npseudo=0, gamma=G100)
    a = m.adherence
    wa = np.bincount(m.ranker - 1, weights=m.weights)
    assert m.ties == [1, 2, 4]
    assert m.logposterior == pytest.approx(
        m.loglik + np.sum(wa * (99 * np.log(a) - 100 * a)), rel=1e-6)


# vcov --------------------------------------------------------------------
VCOV_KEYS = ["vc_fixed", "vc_g", "vc_g50", "vc_gG", "vc_both", "g10", "g100p", "gties"]


def at_r_estimates(m, r):
    m = copy.copy(m)
    m.coefficients = pd.Series(np.asarray(r["coef"], float), index=m.coefficients.index)
    m.adherence = np.asarray(r["adherence"], float)
    m._vcov_cache = None
    return m


@pytest.mark.parametrize("key", VCOV_KEYS)
def test_vcov_with_adherence_matches_r(A, key):
    r = A[key]
    m = (fit(RF, npseudo=0, method="BFGS", adherence=ADH6) if key == "vc_fixed"
         else GAMMA_FITS[key]())
    m = at_r_estimates(m, r)
    for t, k, ref in [("expected", "expected", 1), ("observed", "observed", 1),
                      ("expected", "expected_ref2", 2), ("expected", "expected_refnull", None)]:
        assert np.allclose(vcov(m, ref=ref, type=t), r["vcov"][k], atol=1e-12), k


def test_observed_information_equals_the_hessian_of_the_log_posterior():
    # vcov(type = "observed") is the inverse of minus the Hessian of the
    # log-posterior in worth, tie and log-adherence parameters, with the
    # adherence block eliminated (R checks this against optimHess)
    m = fit(RF, npseudo=0, method="BFGS", gamma=G100)
    fd = m._adherence_fd()
    N, T = 4, 2
    nr = len(m.adherence)
    wa = np.bincount(m.ranker - 1, weights=m.weights, minlength=nr)
    th = np.r_[m._lam(), m._ld()]

    def grad(x):
        t, u = x[:N + T], x[N + T:]
        a = np.exp(u)
        _, g, gu = fd.loglik_grad_adherence(t, a)
        return np.r_[g, gu + wa * (99 - 100 * a)]

    x0 = np.r_[th, np.log(m.adherence)].astype(complex)
    H = np.zeros((len(x0), len(x0)))
    for j in range(len(x0)):
        x = x0.copy()
        x[j] += 1e-30j
        H[:, j] = grad(x).imag / 1e-30
    keep = [k for k in range(len(x0)) if k != 0]
    V = np.zeros((len(x0), len(x0)))
    V[np.ix_(keep, keep)] = np.linalg.inv(-H[np.ix_(keep, keep)])
    assert np.allclose(vcov(m, type="observed").to_numpy(), V[:N + T, :N + T], atol=1e-10)


# trees -------------------------------------------------------------------
def test_pltree_works_with_estimated_adherence_beans(A):
    b, _, G = beans_rankings()
    tree = pltree("G ~ season", data=b.assign(G=list(G)), alpha=0.05, gamma=G10)
    r = A["beans_tree"]
    assert tree.nodeids(terminal=True) == r["nodeids"]
    assert np.array_equal(tree.predict(type="node").astype(int), r["node"])
    assert np.allclose(coef(tree, log=True), r["coef"], atol=1e-3)
    assert -float(tree.logLik()) == pytest.approx(r["objfun"], abs=0.05)


def test_pltree_fails_with_fixed_adherence():
    b, _, G = beans_rankings()
    with pytest.raises(ValueError, match="adherence can not be fixed"):
        pltree("G ~ season", data=b.assign(G=list(G)), alpha=0.05,
               adherence=np.linspace(0.75, 1.25, len(G)))
