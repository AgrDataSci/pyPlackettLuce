"""Port of tests/testthat/test-vcov.R."""
import numpy as np
import pandas as pd
import pytest

from pyplackettluce import PlackettLuce, as_rankings, coef, qvcalc, vcov
from pyplackettluce.datasets import pudding
from conftest import FRUITS, FRUIT_NAMES

R = as_rankings(FRUITS, items=FRUIT_NAMES)
PRIOR = {"mu": np.array([-0.05, -0.05, -2, -3]),
         "Sigma": np.array([[1, 0.5, 0.1, -0.5],
                            [0.5, 1.1, 0.1, 0.1],
                            [0.1, 0.1, 1.2, 0.2],
                            [-0.5, 0.1, 0.2, 1.3]])}


def pudding_rankings():
    p = pudding()
    rows = []
    for i, j in zip(p["i"], p["j"]):
        rows.append([i, j])
    for i, j in zip(p["i"], p["j"]):
        rows.append([j, i])
    for i, j in zip(p["i"], p["j"]):
        rows.append([[i, j], None])
    Rp = as_rankings(rows, input="orderings")
    w = np.r_[p["w_ij"], p["w_ji"], p["t_ij"]]
    return Rp, w


def test_vcov_matches_gnm_partial_ties(ref):
    noprior = PlackettLuce(R, npseudo=0)
    assert np.allclose(vcov(noprior), ref["fruits_mle"]["vcov"], atol=1e-9)


def test_qvcalc_works_with_different_ref():
    noprior = PlackettLuce(R, npseudo=0)
    a = qvcalc(noprior).qvframe[["quasiSE", "quasiVar"]]
    b = qvcalc(noprior, ref=None).qvframe[["quasiSE", "quasiVar"]]
    assert np.allclose(a, b, atol=1e-8)


def test_vcov_normal_prior(ref):
    m = PlackettLuce(R, npseudo=0, normal={"mu": np.ones(4), "Sigma": np.diag(np.full(4, 1e6))})
    noprior = PlackettLuce(R, npseudo=0, start=coef(m, log=False), maxit=0)
    assert np.allclose(vcov(m), vcov(noprior), atol=1e-5)
    m = PlackettLuce(R, npseudo=0, normal=PRIOR)
    # R fits priors with BFGS (reltol 1.5e-8): agreement to about 1e-5
    assert np.allclose(coef(m), ref["fruits_normal"]["coef"], atol=1e-4)
    assert np.allclose(vcov(m), ref["fruits_normal"]["vcov"], atol=1e-4)
    m = PlackettLuce(R, npseudo=0, normal=PRIOR, weights=np.full(6, 50))
    assert np.allclose(vcov(m), ref["fruits_normal_w50"]["vcov"], atol=1e-5)


def test_vcov_works_with_different_ref_pudding(ref):
    Rp, w = pudding_rankings()
    mod = PlackettLuce(Rp, npseudo=0, weights=w)
    V = vcov(mod).to_numpy()
    n = V.shape[0]
    D = np.eye(n)
    D[:6, 1] -= 1
    assert np.allclose(vcov(mod, ref=2), D @ V @ D.T)
    D = np.eye(n)
    D[:6, 1:3] -= 1 / 2
    assert np.allclose(vcov(mod, ref=[2, 3]), D @ V @ D.T)
    D = np.eye(n)
    D[:6, :6] -= 1 / 6
    assert np.allclose(vcov(mod, ref=None), D @ V @ D.T)
    assert np.allclose(vcov(mod, ref=[2, 3]), ref["pudding"]["vcov_ref23"], atol=1e-8)
    assert np.allclose(vcov(mod, ref=None), ref["pudding"]["vcov_refnull"], atol=1e-8)
