"""Port of tests/testthat/test-agrank.R.

The R test compares with a stochastic gradient implementation (sgdPL from
AgRank). Here the reference is the R PlackettLuce fit, which matches it.
"""
import numpy as np
import pytest

from pyplackettluce import PlackettLuce, logLik

R = np.array([[1, 2, 3, 0],
              [0, 1, 2, 3],
              [2, 1, 0, 3],
              [1, 2, 3, 0],
              [2, 0, 1, 3],
              [1, 0, 3, 2]])
PRIOR = {"mu": np.array([-0.05, -0.05, -2, -3]),
         "Sigma": np.array([[1, 0.5, 0.1, -0.5],
                            [0.5, 1.1, 0.1, 0.1],
                            [0.1, 0.1, 1.2, 0.2],
                            [-0.5, 0.1, 0.2, 1.3]])}


def test_loglik_matches_agrank(ref):
    mod = PlackettLuce(R, npseudo=0, method="BFGS")
    assert float(logLik(mod)) == pytest.approx(ref["triples_mle"]["loglik"], rel=1e-6)


def test_loglik_matches_agrank_with_normal_prior(ref):
    mod = PlackettLuce(R, npseudo=0, normal=PRIOR, start=np.r_[np.exp(PRIOR["mu"])])
    assert mod.logposterior == pytest.approx(ref["triples_normal"]["logposterior"], rel=1e-5)
    # R fits priors with optim's BFGS (reltol 1.5e-8), so its estimates are
    # accurate to about 1e-5; the Python fit is converged to machine precision
    assert np.allclose(mod.coef(), ref["triples_normal"]["coef"], atol=1e-4)
