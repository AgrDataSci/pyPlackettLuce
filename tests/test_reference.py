"""Port of tests/testthat/test-reference.R."""
import numpy as np

from pyplackettluce import PlackettLuce, coef
from conftest import FRUITS, FRUIT_NAMES


def test_ref_implementation_in_coef_is_correct(ref):
    mod = PlackettLuce(FRUITS)
    mod = PlackettLuce(__import__("pyplackettluce").as_rankings(FRUITS, items=FRUIT_NAMES))
    cc = np.log(mod.coefficients.to_numpy())
    cc[:4] = cc[:4] - cc[1]
    assert np.allclose(coef(mod, ref=2), cc, atol=1e-12)
    assert np.allclose(coef(mod, ref="banana"), cc, atol=1e-12)
    assert np.allclose(coef(mod, ref=2), ref["fruits"]["coef_ref2"], atol=1e-6)
