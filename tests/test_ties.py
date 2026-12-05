"""Port of tests/testthat/test-ties.R (tie orders that are not all observed)."""
import numpy as np
import pytest

from pyplackettluce import PlackettLuce, as_rankings, coef, estfun, fitted, logLik, vcov
from pyplackettluce._likelihood import Design

NAMES = ["apple", "banana", "orange", "pear"]
R = as_rankings(np.array([[1, 2, 0, 0], [4, 1, 2, 3], [2, 1, 1, 1], [1, 2, 3, 0],
                          [2, 1, 3, 0], [1, 0, 3, 2], [1, 1, 1, 1]]), items=NAMES)
R2 = as_rankings(np.array([[1, 2, 0, 0], [4, 1, 2, 3], [2, 1, 1, 0], [1, 2, 3, 0],
                           [2, 1, 3, 0], [1, 0, 3, 2], [1, 1, 1, 1]]), items=NAMES)


def test_works_with_missing_tie_orders(ref):
    m1 = PlackettLuce(R, npseudo=0)
    r = ref["ties_R"]
    assert np.allclose(coef(m1), r["coef"], atol=1e-6)
    assert float(logLik(m1)) == pytest.approx(r["loglik"], rel=1e-10)
    assert logLik(m1).df == r["df"]
    m2 = PlackettLuce(R2, npseudo=0)
    r = ref["ties_R2"]
    assert m2.ties == [1, 2, 4]
    assert np.allclose(coef(m2), r["coef"], atol=1e-6)
    assert float(logLik(m2)) == pytest.approx(r["loglik"], rel=1e-10)
    assert logLik(m2).df == r["df"]
    assert np.allclose(fitted(m2, aggregate=False)["fitted"], r["fitted"], atol=1e-6)
    assert np.allclose(vcov(m2), r["vcov"], atol=1e-6)
    # score of the observed data is zero at the MLE
    assert np.allclose(estfun(m2, ref=None).sum(axis=0), 0, atol=1e-6)
    assert np.allclose(estfun(m2, ref=None).sum(axis=0), r["estfun_colsums"], atol=1e-6)


def test_sufficient_statistics_for_missing_tie_orders():
    # A and B of the R test: weighted counts of items in selected sets
    d = Design(R2.matrix).data(np.ones(7), npseudo=0)
    A = [1 + 1 + 1 + 1 + 1 / 4, 1 + 1 / 2 + 1 + 1 + 1 / 4, 1 + 1 / 2 + 1 / 4, 1 + 1 + 1 / 4]
    assert np.allclose(d.B, A)
    assert d.tie_orders == [2, 4]
    assert np.allclose(d.C, [1, 1])
