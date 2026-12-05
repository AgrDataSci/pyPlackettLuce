"""Port of tests/testthat/test-log-likelihood.R.

R checks against legacy code, gnm, BradleyTerry2 and Hunter's MM
algorithm. These all agree with R's PlackettLuce, which is the reference
here (tests/fixtures/r_reference.json).
"""
import numpy as np
import pandas as pd
import pytest

from pyplackettluce import PlackettLuce, as_rankings, coef, logLik
from conftest import FIX, FRUITS, FRUIT_NAMES

COEF_TOL = 1e-6
LOGLIK_TOL = 1e-10


def check(mod, r):
    assert np.allclose(coef(mod), r["coef"], atol=COEF_TOL)
    assert float(logLik(mod)) == pytest.approx(r["loglik"], rel=LOGLIK_TOL)
    assert logLik(mod).df == r["df"]


def test_fake_partial_rankings_with_ties(ref):
    mod = PlackettLuce(as_rankings(FRUITS, items=FRUIT_NAMES), npseudo=0)
    check(mod, ref["fruits_mle"])
    # null deviance matches glm
    assert -2 * mod.null_loglik == pytest.approx(-2 * ref["fruits_mle"]["null_loglik"])
    assert mod.df_null == ref["fruits_mle"]["df_null"]


def test_fake_paired_comparisons(ref):
    M = np.array([[1, 2], [3, 1], [1, 4], [2, 1], [2, 3], [4, 3]])
    mod = PlackettLuce(as_rankings(M, input="orderings"), npseudo=0)
    check(mod, ref["pairs"])
    assert mod.null_loglik == pytest.approx(ref["pairs"]["null_loglik"])
    assert mod.df_null == ref["pairs"]["df_null"]


def test_icehockey_matches_btm(ref):
    R = pd.read_csv(FIX / "icehockey_rankings.csv").to_numpy()
    mod = PlackettLuce(R, npseudo=0)
    assert np.allclose(coef(mod), ref["icehockey"]["coef"], atol=COEF_TOL)
    assert float(logLik(mod)) == pytest.approx(ref["icehockey"]["loglik"], rel=LOGLIK_TOL)
    assert logLik(mod).df == ref["icehockey"]["df"]


def test_fake_partial_rankings_no_ties(ref):
    M = np.array([[1, 2, 0, 0], [3, 1, 4, 0], [1, 4, 0, 0],
                  [2, 1, 4, 3], [2, 3, 4, 0], [1, 2, 3, 0]])
    mod = PlackettLuce(as_rankings(M, input="orderings"), npseudo=0)
    check(mod, ref["partial"])
