"""Port of tests/testthat/test-start.R."""
import numpy as np

from pyplackettluce import PlackettLuce, as_grouped_rankings, coef, plfit
from conftest import LABELS, topmodel

R = np.array([[1, 2, 0, 0], [4, 1, 2, 3], [2, 1, 1, 1], [2, 1, 0, 0],
              [1, 2, 3, 0], [2, 1, 1, 0], [1, 0, 3, 2]])


def test_starting_at_solution_returns_same_solution_npseudo_0():
    mod = PlackettLuce(R, npseudo=0)
    mod2 = PlackettLuce(R, start=coef(mod, log=False), npseudo=0)
    mod3 = PlackettLuce(R, start=coef(mod), npseudo=0)
    mod4 = PlackettLuce(R, start=np.asarray(coef(mod, log=False)), npseudo=0)
    assert mod2.iter == 0 and mod3.iter == 0 and mod4.iter == 0
    for m in (mod2, mod3, mod4):
        assert np.allclose(coef(mod), coef(m), atol=1e-6)


def test_starting_at_solution_returns_same_solution_npseudo_05():
    mod = PlackettLuce(R, npseudo=0.5)
    mod2 = PlackettLuce(R, start=coef(mod, log=False), npseudo=0.5)
    mod3 = PlackettLuce(R, start=coef(mod), npseudo=0.5)
    mod4 = PlackettLuce(R, start=np.asarray(coef(mod, log=False)), npseudo=0.5)
    mod5 = PlackettLuce(R, start=np.asarray(coef(mod, log=False)), npseudo=0.5, maxit=0)
    assert mod2.iter == 0 and mod3.iter == 0
    assert mod4.iter > 0
    assert mod5.iter == 0
    for m in (mod2, mod3, mod4):
        assert np.allclose(coef(mod), coef(m), atol=1e-6)


def test_plfit_works_with_start():
    pc, _ = topmodel()
    G = as_grouped_rankings(pc.to_numpy(), labels=LABELS)
    for npseudo in (0, 0.5):
        m = plfit(G, npseudo=npseudo, ref="Anja", estfun=True, object=True)
        m2 = plfit(G, npseudo=npseudo, ref="Anja", estfun=True, object=True,
                   start=m["object"].coef())
        assert m2["object"].iter == 0
        assert np.allclose(m["coefficients"], m2["coefficients"])
