"""Port of tests/testthat/test-S3-methods.R (printed output and fitted)."""
import numpy as np
import pytest

from pyplackettluce import AIC, PlackettLuce, as_rankings, coef, deviance, fitted, summary

R = as_rankings(np.array([[1, 2, 0], [3, 1, 2], [2, 1, 1], [1, 2, 3], [2, 1, 1], [1, 0, 2]]),
                items=["apple", "banana", "orange"])


def test_print_coef_and_summary(ref):
    m = PlackettLuce(R)
    assert np.allclose(coef(m), [0.0, 0.2867987, -0.4636687, -1.0701129], atol=5e-8)
    s = summary(m)
    assert np.allclose(s.coefficients["Std. Error"].to_numpy()[1:], [1.0129, 1.0280, 0.9043],
                       atol=5e-5)
    assert round(deviance(m), 2) == 21.61
    assert round(AIC(m), 2) == 27.61
    assert m.df_residual == 25
    txt = repr(s)
    assert "Residual deviance:  21.61 on 25 degrees of freedom" in txt
    assert "AIC:  27.61" in txt


def test_fitted(ref):
    m = PlackettLuce(R)
    r = ref["fruits3"]
    f = fitted(m)
    assert np.allclose(f["fitted"], r["fitted"], atol=1e-6)
    assert list(f["n"]) == r["fitted_n"]
    assert np.allclose(fitted(m, aggregate=False)["fitted"], r["fitted_noagg"], atol=1e-6)
    assert np.allclose(fitted(m, free=False)["fitted"], r["fitted_notfree"], atol=1e-6)


def test_fitted_with_weights():
    m1 = PlackettLuce(R)
    m2 = PlackettLuce(R[[0, 1, 2, 3, 5]], weights=[1, 1, 2, 1, 1])
    f1 = fitted(m1)
    f2 = fitted(m2)
    assert np.allclose(f1["fitted"], f2["fitted"], atol=1e-6)
    assert list(f1["n"]) == list(f2["n"])
