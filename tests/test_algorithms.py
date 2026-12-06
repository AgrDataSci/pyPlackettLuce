"""Port of tests/testthat/test-algorithms.R, plus checks that each `method`
is honoured.

Iterative scaling follows R step by step from R's starting values, so
iteration counts, early stops with `maxit` and Steffensen acceleration
match R. BFGS and L-BFGS use scipy and reach the same optimum.
"""
import warnings

import numpy as np
import pytest

from pyplackettluce import PlackettLuce, as_rankings, coef, logLik, summary
from pyplackettluce.datasets import nascar, pudding
from conftest import FRUITS

R = FRUITS


@pytest.fixture(scope="module")
def IS(ref):
    return ref["iterative_scaling"]


def same_fit(m, r, atol=1e-12):
    assert np.allclose(coef(m, log=False), r["coef"], atol=atol)
    assert m.loglik == pytest.approx(r["loglik"], rel=1e-12)
    assert m.conv == r["conv"]


def test_bfgs_gives_same_loglik_and_coef_as_iterative_scaling(ref, IS):
    m1 = PlackettLuce(R)
    m2 = PlackettLuce(R, method="BFGS")
    m3 = PlackettLuce(R, method="L-BFGS")
    for m in (m2, m3):
        assert float(logLik(m)) == pytest.approx(float(logLik(m1)), rel=1e-6)
        assert np.allclose(coef(m), coef(m1), atol=1e-6)
    assert np.allclose(coef(m1), ref["fruits"]["coef"], atol=1e-6)
    assert np.allclose(coef(m2, log=False), IS["fruits_bfgs"]["coef"], atol=1e-6)


def test_methods_are_honoured():
    m1 = PlackettLuce(R)
    m2 = PlackettLuce(R, method="BFGS")
    m3 = PlackettLuce(R, method="L-BFGS")
    # iterative scaling counts iterations, the optimisers count evaluations
    assert isinstance(m1.iter, int)
    assert set(m2.iter) == {"function", "gradient"}
    assert set(m3.iter) == {"function", "gradient"}
    assert not np.array_equal(coef(m1).to_numpy(), coef(m2).to_numpy())


def test_unknown_method_is_an_error():
    with pytest.raises(ValueError, match="should be one of"):
        PlackettLuce(R, method="newton")


def test_prior_switches_to_bfgs_and_refuses_iterative_scaling():
    prior = {"mu": np.zeros(4), "Sigma": np.eye(4)}
    m = PlackettLuce(R, normal=prior)
    assert set(m.iter) == {"function", "gradient"}
    with pytest.raises(ValueError, match="cannot be"):
        PlackettLuce(R, normal=prior, method="iterative scaling")


@pytest.mark.parametrize("key,args", [
    ("fruits", {}),
    ("fruits_npseudo0", {"npseudo": 0}),
    ("fruits_maxit3", {"maxit": 3}),
    ("fruits_no_steffensen", {"steffensen": 0}),
])
def test_iterative_scaling_follows_r(IS, key, args):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = PlackettLuce(R, **args)
    assert m.iter == IS[key]["iter"]
    same_fit(m, IS[key])


def test_iterations_stop_early_with_a_warning():
    with pytest.warns(UserWarning, match="not converged"):
        PlackettLuce(R, maxit=3)


def pudding_rankings():
    p = pudding()
    rows = [[i, j] for i, j in zip(p["i"], p["j"])]
    rows += [[j, i] for i, j in zip(p["i"], p["j"])]
    rows += [[[i, j], None] for i, j in zip(p["i"], p["j"])]
    w = np.r_[p["w_ij"], p["w_ji"], p["t_ij"]]
    return as_rankings(rows, input="orderings"), w


def test_iterative_scaling_with_ties_follows_r(IS):
    Rp, w = pudding_rankings()
    with pytest.warns(UserWarning):
        m7 = PlackettLuce(Rp, weights=w, npseudo=0, maxit=7)
    assert m7.iter == 7
    same_fit(m7, IS["pudding_maxit7"])
    m = PlackettLuce(Rp, weights=w, npseudo=0)
    # run to convergence, the last Steffensen steps decide within rounding
    # when the stopping statistic first falls below 1e-7: R stops at 11,
    # other machines at 9 or 10, with estimates at the same optimum
    assert IS["pudding"]["iter"] - 3 <= m.iter <= IS["pudding"]["iter"]
    assert m.conv == 0
    same_fit(m, IS["pudding"], atol=1e-8)


def test_iterative_scaling_with_many_items_follows_r(IS):
    df = nascar()
    m = PlackettLuce(as_rankings(df, input="orderings", items=df.attrs["drivers"]))
    assert m.iter == IS["nascar"]["iter"]
    same_fit(m, IS["nascar"])
