"""Port of tests/testthat/test-estfun.R.

The R test uses fixed adherence, which is not ported. The same identity is
checked without adherence: the score contributions per ranking sum to the
score of the whole data set, which is zero at the maximum likelihood
estimate, and they match R's estfun.
"""
import numpy as np

from pyplackettluce import PlackettLuce, as_rankings, estfun
from pyplackettluce._likelihood import Design
from conftest import FRUITS, FRUIT_NAMES


def test_estfun_matches_r(ref):
    mod = PlackettLuce(as_rankings(FRUITS, items=FRUIT_NAMES), npseudo=0)
    E = estfun(mod, ref=None)
    assert np.allclose(E, ref["fruits_mle"]["estfun"], atol=1e-6)


def test_estfun_sums_to_score_away_from_the_mle():
    w = np.array([2, 7, 3, 4, 10, 5])
    fd = Design(FRUITS).data(w)
    theta = np.log(np.r_[np.linspace(0.25, 0.75, 4), np.linspace(0.5, 1.5, 2)])
    E = fd.estfun(theta)
    _, g = fd.loglik_grad(theta)
    assert np.allclose(E.sum(axis=0), g)
