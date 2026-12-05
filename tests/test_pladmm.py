"""Port of test-admm.R, test-S3-methods-PLADMM.R, test-estfun-PLADMM.R,
test-itempar-PLADMM.R and test-predict-PLADMM.R.

The R tests compare pladmm() with PlackettLuce(), survival::coxph() and
BradleyTerry2::BTm(). Here the PLADMM values come from R
(tests/fixtures/make_fixtures.R) and the comparisons with PlackettLuce use
the Python port."""
import numpy as np
import pandas as pd
import pytest

from pyplackettluce import (PlackettLuce, aggregate, anova, as_rankings, coef, deviance,
                            estfun, fitted, itempar, logLik, pladmm, predict, summary, vcov)
from pyplackettluce.datasets import salad

COEF_TOL = 1e-4


def all_equal(a, b, tol=COEF_TOL):
    """R's expect_equal(): mean relative difference below the tolerance."""
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    scale = np.mean(np.abs(b))
    diff = np.mean(np.abs(a - b))
    return diff / scale < tol if scale > tol else diff < tol


@pytest.fixture(scope="module")
def features():
    return pd.DataFrame({"salad": list("ABCD"), "acetic": [0.5, 0.5, 1, 0],
                         "gluconic": [0, 10, 0, 10]})


@pytest.fixture(scope="module")
def salad_rankings():
    return as_rankings(salad())


@pytest.fixture(scope="module")
def salad_pairs(salad_rankings):
    m = salad_rankings.matrix.copy()
    m[np.isin(m, [3, 4])] = 0
    return as_rankings(m, items=salad_rankings.items)


@pytest.fixture(scope="module")
def P(ref):
    return ref["pladmm"]


def matches_r(m, r, atol=1e-10):
    assert np.allclose(m.coefficients, r["coef"], atol=atol)
    assert list(m.coefficients.index) == r["coef_names"]
    assert np.allclose(m.pi, r["pi"], atol=atol)
    assert np.allclose(m.tilde_pi, r["tilde_pi"], atol=atol)
    assert np.allclose(m.loglik, r["loglik"], atol=atol)
    assert m.iter == r["iter"]
    assert m.df_residual == r["df_residual"]
    assert m.rank == r["rank"]
    assert np.allclose(vcov(m), r["vcov"], atol=atol)
    assert np.allclose(estfun(m), r["estfun"], atol=atol)
    assert np.allclose(fitted(m), r["fitted"], atol=atol)
    assert deviance(m) == pytest.approx(r["deviance"], rel=1e-10)


# test-admm.R -----------------------------------------------------------
def test_pladmm_works_for_partial_rankings_fruits(P):
    M = np.array([[1, 2, 0, 0], [3, 1, 4, 0], [1, 4, 0, 0], [2, 1, 4, 3], [2, 3, 4, 0],
                  [1, 2, 3, 0]])
    R = as_rankings(M, input="orderings", items=["apple", "banana", "orange", "pear"])
    dat = pd.DataFrame({"fruit": pd.Categorical(R.items, categories=R.items)})
    partial_PLADMM = pladmm(R, "~ fruit", dat, rho=1, rtol=1e-5)
    partial_PL = PlackettLuce(R, npseudo=0)
    matches_r(partial_PLADMM, P["fruit"])
    lw = np.log(coef(partial_PL, log=False).to_numpy())
    assert all_equal(np.log(partial_PLADMM.pi), lw)
    assert all_equal(np.log(partial_PLADMM.tilde_pi), lw)
    assert all_equal(coef(partial_PLADMM)[1:], coef(partial_PL)[1:])
    assert float(logLik(partial_PLADMM)) == pytest.approx(float(logLik(partial_PL)), rel=COEF_TOL)
    assert partial_PLADMM.df_residual == partial_PL.df_residual


def test_pladmm_worth_matches_plackettluce_salad(salad_rankings, features, P):
    res0_PLADMM = pladmm(salad_rankings, "~ salad", data=features, rho=8)
    res0_PL = PlackettLuce(salad_rankings, npseudo=0)
    matches_r(res0_PLADMM, P["salad0"])
    lw = np.log(coef(res0_PL, log=False).to_numpy())
    assert all_equal(np.log(res0_PLADMM.pi), lw)
    assert all_equal(res0_PLADMM.x.to_numpy() @ coef(res0_PLADMM).to_numpy(), lw)
    assert all_equal(coef(res0_PLADMM)[1:], coef(res0_PL)[1:], 10 * COEF_TOL)
    assert float(logLik(res0_PLADMM)) == pytest.approx(float(logLik(res0_PL)), rel=COEF_TOL)


def test_pladmm_matches_rank_ordered_logit_salad(salad_rankings, features, P):
    res = pladmm(salad_rankings, "~ acetic + gluconic", data=features, rho=8)
    matches_r(res, P["salad"])
    lam = res.x.to_numpy() @ coef(res).to_numpy()
    assert all_equal(np.log(res.pi), lam)
    ro = P["coxph"]
    assert all_equal(coef(res)[1:], ro["coef"])
    assert float(logLik(res)) == pytest.approx(ro["loglik"], rel=COEF_TOL)
    assert all_equal(vcov(res), ro["vcov"])


def test_pladmm_works_with_weights_salad(salad_rankings, features, P):
    res0 = pladmm(salad_rankings, "~ salad", data=features, rho=8)
    agg = aggregate(salad_rankings)
    res1 = pladmm(agg.ranking, "~ salad", data=features, weights=agg.freq, rho=8)
    res2 = pladmm(agg, "~ salad", data=features, rho=8)
    matches_r(res1, P["agg"])
    for r in (res1, res2):
        assert np.allclose(coef(res0), coef(r), atol=1e-12)
        assert np.allclose(res0.pi, r.pi, atol=1e-12)
        assert np.allclose(vcov(res0), vcov(r), atol=1e-12)
        assert np.allclose(anova(res0).to_numpy(float), anova(r).to_numpy(float),
                           atol=1e-10, equal_nan=True)
        assert deviance(res0) == pytest.approx(deviance(r))
        assert np.allclose(estfun(res0).sum(), estfun(r).sum())
        assert np.allclose(fitted(res0), fitted(r))
        assert np.allclose(itempar(res0), itempar(r))
    # aggregated scores are the sums of the scores of the identical rankings
    keys = [tuple(row) for row in salad_rankings.matrix]
    agg_keys = [tuple(row) for row in agg.ranking.matrix]
    summed = np.array([estfun(res0).to_numpy()[[k == a for k in keys]].sum(axis=0)
                       for a in agg_keys])
    assert np.allclose(summed, estfun(res1), atol=1e-10)


def test_anova(salad_rankings, features, P):
    res0 = pladmm(salad_rankings, "~ salad", data=features, rho=8)
    res = pladmm(salad_rankings, "~ acetic + gluconic", data=features, rho=8)
    for a, r in [(anova(res0), P["salad0"]["anova"]), (anova(res), P["salad"]["anova"]),
                 (anova(res0, res), P["salad"]["anova2"])]:
        for col in a.columns:
            expect = np.array([np.nan if v is None else v for v in r[col]], float)
            assert np.allclose(a[col].to_numpy(float), expect, atol=1e-8, equal_nan=True), col


# test-S3-methods-PLADMM.R ---------------------------------------------
def test_print_and_summary(salad_rankings, features):
    res = pladmm(salad_rankings, "~ acetic + gluconic", data=features, rho=8)
    txt = repr(res)
    assert "-4.8410" in txt and "3.2743" in txt and "0.2739" in txt
    s = repr(summary(res))
    assert "0.5765" in s and "5.680" in s and "1.35e-08" in s
    assert "152.9 on 190 degrees of freedom" in s and "AIC:  156.9" in s
    assert "Number of iterations: 14" in s


# test-estfun-PLADMM.R --------------------------------------------------
def test_pladmm_estfun_matches_plackettluce_salad(salad_rankings, features, P):
    res0 = pladmm(salad_rankings, "~ salad", data=features, rho=8, rtol=1e-5)
    matches_r(res0, P["salad0_tight"])
    pl = PlackettLuce(salad_rankings, npseudo=0)
    assert all_equal(estfun(res0), estfun(pl).to_numpy())


def test_pladmm_estfun_matches_rank_ordered_logit_salad(salad_rankings, features, P):
    res = pladmm(salad_rankings, "~ acetic + gluconic", data=features, rho=8, rtol=1e-5)
    matches_r(res, P["salad_tight"])
    assert all_equal(estfun(res), P["coxph"]["estfun"])


# test-itempar-PLADMM.R -------------------------------------------------
ITEMPAR_CASES = [("itempar", {}), ("itempar_log", {"log": True}),
                 ("itempar_ref1", {"ref": 1}), ("itempar_ref1_log", {"ref": 1, "log": True}),
                 ("itempar_ref12_log", {"ref": [1, 2], "log": True}),
                 ("itempar_ref2_alias", {"ref": 2, "alias": False, "log": True})]


@pytest.mark.parametrize("key,args", ITEMPAR_CASES)
def test_pladmm_itempar_works_for_standard_pl_salad(salad_rankings, features, P, key, args):
    res0 = pladmm(salad_rankings, "~ salad", data=features, rho=8, rtol=1e-5)
    ip = itempar(res0, **args)
    r = P["salad0_tight"][key]
    assert np.allclose(ip, r["value"], atol=1e-10)
    assert np.allclose(ip.vcov, r["vcov"], atol=1e-10)
    assert list(ip.index) == r["names"]
    assert ip.model == "PLADMM"
    pl = itempar(PlackettLuce(salad_rankings, npseudo=0), **args)
    assert all_equal(ip, pl)
    assert all_equal(ip.vcov, pl.vcov)


def test_pladmm_itempar_works_for_standard_pl_salad_pairs(salad_pairs, features, P):
    res0 = pladmm(salad_pairs, "~ salad", data=features, rho=1, rtol=1e-6)
    matches_r(res0, P["pairs0"])
    pl = PlackettLuce(salad_pairs, npseudo=0)
    for args in [{}, {"log": True}, {"ref": 1}, {"ref": 1, "log": True},
                 {"ref": [1, 2], "log": True}, {"ref": 2, "alias": False, "log": True}]:
        a, b = itempar(res0, **args), itempar(pl, **args)
        assert all_equal(a, b)
        assert all_equal(a.vcov, b.vcov)


def test_pladmm_itempar_works_for_pl_with_covariates_salad_pairs(salad_pairs, features, P):
    res = pladmm(salad_pairs, "~ acetic + gluconic", data=features, rho=2)
    r = P["pairs"]
    matches_r(res, r)
    ability = np.array(r["bt_ability"])
    ip = itempar(res, ref=1, log=True)
    assert all_equal(ip, ability - ability[0])
    assert np.allclose(ip.vcov, r["itempar_ref1_log"]["vcov"], atol=1e-10)
    X1 = res.x.to_numpy()[:, 1:]
    V = X1 @ vcov(res).to_numpy() @ X1.T
    assert all_equal(np.sqrt(np.diag(V)), r["bt_se"])
    pi = itempar(res)
    alpha = np.exp(ability)
    assert all_equal(pi, alpha / alpha.sum())
    assert np.allclose(pi.vcov, r["itempar"]["vcov"], atol=1e-10)


# test-predict-PLADMM.R -------------------------------------------------
def test_pladmm_predict_works_for_standard_pl_salad(salad_rankings, features, P):
    res0 = pladmm(salad_rankings, "~ salad", data=features, rho=8, rtol=1e-5)
    r = P["salad0_tight"]
    assert all_equal(predict(res0), np.log(res0.tilde_pi))
    assert np.allclose(predict(res0), fitted(res0))
    new = predict(res0, newdata=features.iloc[:2])
    assert np.allclose(new, predict(res0)[:2])
    assert np.allclose(new, r["predict_new"], atol=1e-10)
    assert list(new.index) == ["1", "2"]
    assert np.allclose(predict(res0, type="itempar"), itempar(res0))
    w = itempar(res0)[:2]
    assert np.allclose(predict(res0, type="itempar", newdata=features.iloc[:2]), w / w.sum())
    assert np.allclose(predict(res0, type="itempar", newdata=features.iloc[:2]),
                       r["predict_itempar_new"], atol=1e-10)


def test_pladmm_predict_works_for_pl_with_covariates_salad_pairs(salad_pairs, features, P):
    res = pladmm(salad_pairs, "~ acetic + gluconic", data=features, rho=2)
    r = P["pairs"]
    assert all_equal(predict(res) - coef(res).iloc[0], r["bt_ability"])
    assert all_equal(predict(res, se_fit=True)["se_fit"], r["bt_se"])
    assert np.allclose(predict(res, se_fit=True)["se_fit"], r["predict_se"], atol=1e-10)
    pred1 = predict(res, type="itempar", ref=[2, 3], se_fit=True)
    pred2 = predict(res, type="itempar", newdata=features.iloc[1:3], se_fit=True)
    assert list(pred2["fit"].index) == ["2", "3"]
    assert all_equal(pred1["fit"][1:3], pred2["fit"])
    assert all_equal(pred1["se_fit"][1:3], pred2["se_fit"])
    assert np.allclose(pred1["fit"], r["pred1"]["fit"], atol=1e-10)
    assert np.allclose(pred2["se_fit"], r["pred2"]["se.fit"], atol=1e-10)


def test_pladmm_predict_works_for_pl_with_other_contrasts_salad_pairs(salad_pairs, features, P):
    res = pladmm(salad_pairs, "~ salad", data=features, rho=1,
                 contrasts={"salad": "contr.sum"}, rtol=1e-5)
    r = P["pairs_sum"]
    matches_r(res, r)
    assert list(coef(res).index) == ["(Intercept)", "salad1", "salad2", "salad3"]
    assert np.allclose(predict(res), r["predict"], atol=1e-10)
    assert np.allclose(predict(res, se_fit=True)["se_fit"], r["predict_se"], atol=1e-10)
    pred1 = predict(res, type="itempar", ref=[2, 3], se_fit=True)
    pred2 = predict(res, type="itempar", newdata=features.iloc[1:3], se_fit=True)
    assert all_equal(pred1["fit"][1:3], pred2["fit"])
    assert all_equal(pred1["se_fit"][1:3], pred2["se_fit"])


def test_formula_must_keep_the_intercept(salad_rankings, features):
    with pytest.raises(ValueError, match="intercept"):
        pladmm(salad_rankings, "~ acetic + gluconic - 1", data=features)
    with pytest.raises(ValueError):
        pladmm(salad_rankings, "~ acetic", data=features.iloc[:3])
