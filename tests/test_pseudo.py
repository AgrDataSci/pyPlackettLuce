"""Port of tests/testthat/test-pseudo.R."""
import numpy as np
import pytest

from pyplackettluce import PlackettLuce, as_rankings, coef, estfun, group, logLik


def model_check(mod, r):
    assert np.allclose(coef(mod), r["coef"], atol=1e-6)
    assert float(logLik(mod)) == pytest.approx(r["loglik"], rel=1e-7)
    assert mod.df_residual == r["df_residual"]
    assert mod.rank == r["rank"]


X = as_rankings(np.array([[1, 2, 0, 0], [2, 1, 3, 0], [0, 0, 1, 2], [0, 0, 2, 1]]))


def test_coef_and_loglik_weakly_connected_network(ref):
    model_check(PlackettLuce(X, npseudo=1), ref["pseudo1"])


def test_pseudodata_works_with_grouped_rankings(ref):
    G = group(X, [1, 1, 2, 2])
    m1 = PlackettLuce(X, npseudo=1)
    m2 = PlackettLuce(G, npseudo=1)
    assert np.allclose(coef(m1), coef(m2), atol=1e-6)
    assert float(logLik(m1)) == pytest.approx(float(logLik(m2)))
    model_check(m2, ref["pseudo1_grouped"])


def test_non_integer_pseudo_data_works(ref):
    G = group(X, [1, 1, 2, 2])
    m3 = PlackettLuce(G, npseudo=0.5)
    model_check(m3, ref["pseudo05_grouped"])
    assert np.allclose(estfun(m3).sum(axis=0), ref["pseudo05_grouped"]["estfun_colsums"],
                       atol=1e-6)
    m5 = PlackettLuce(G, npseudo=0.5, method="BFGS")
    assert np.allclose(coef(m3), coef(m5), atol=1e-6)


ALWAYS_LOSES = np.array([[1, 2, 0, 0], [2, 0, 1, 0], [1, 0, 0, 2],
                         [2, 1, 0, 0], [0, 1, 2, 0], [0, 0, 2, 0]])


def test_disconnected_network_one_always_loses():
    R = as_rankings(ALWAYS_LOSES, items=list("abcd"), verbose=False)
    with pytest.raises(ValueError):
        PlackettLuce(R, npseudo=0)
    PlackettLuce(R[:, [0, 1, 2]], npseudo=0)
    PlackettLuce(R)


@pytest.mark.parametrize("X", [
    np.array([[1, 2, 0, 0], [2, 1, 3, 0], [0, 0, 1, 2], [0, 0, 2, 1]]),
    np.array([[1, 2, 0, 0], [2, 1, 0, 0], [0, 0, 1, 2], [0, 0, 2, 1]]),
    np.array([[4, 1, 2, 3], [0, 2, 1, 3]]),
    np.array([[1, 2, 3, 4], [1, 3, 2, 4]]),
])
def test_disconnected_network_errors_without_pseudodata(X):
    R = as_rankings(X)
    with pytest.raises(ValueError, match="not fully connected"):
        PlackettLuce(R, npseudo=0)
    PlackettLuce(R)
