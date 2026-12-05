"""Port of tests/testthat/test-algorithms.R.

R offers iterative scaling, BFGS and L-BFGS. The Python port maximises the
likelihood one way for every `method`, so all give the same fit, and the
fit equals R's iterative scaling solution.
"""
import numpy as np
import pytest

from pyplackettluce import PlackettLuce, coef, logLik
from conftest import FRUITS, FRUIT_NAMES

R = FRUITS


def test_bfgs_gives_same_loglik_and_coef_as_iterative_scaling(ref):
    m1 = PlackettLuce(R)
    m2 = PlackettLuce(R, method="BFGS")
    m3 = PlackettLuce(R, method="L-BFGS")
    for m in (m2, m3):
        assert float(logLik(m)) == pytest.approx(float(logLik(m1)), rel=1e-6)
        assert np.allclose(coef(m), coef(m1), atol=1e-6)
    assert np.allclose(coef(m1), ref["fruits"]["coef"], atol=1e-6)
