"""Port of tests/testthat/test-simulate.R."""
import numpy as np

from pyplackettluce import PlackettLuce, coef, simulate
from conftest import FRUITS


def test_the_seed_argument_is_respected():
    mod = PlackettLuce(FRUITS)
    s1 = simulate(mod, 5, seed=112)
    s2 = simulate(mod, 4, seed=112)
    for k in ("sim_1", "sim_2", "sim_3"):
        assert s1[k] == s2[k]


def test_simulation_recovers_parameters_on_average():
    # The R test compares with the first version of the package; here the
    # mean estimate over simulations is close to the generating values.
    from pyplackettluce.datasets import salad

    mod = PlackettLuce(np.vstack([salad().to_numpy()] * 5), npseudo=0)
    sims = simulate(mod, 50, seed=123)
    est = np.mean([coef(PlackettLuce(s, npseudo=0.5)).to_numpy() for s in sims.values()], axis=0)
    assert np.allclose(est, coef(mod).to_numpy(), atol=0.1)


def test_simulate_with_ties_keeps_ranked_items():
    mod = PlackettLuce(FRUITS)
    s = simulate(mod, 2, seed=1)["sim_1"]
    assert np.array_equal(s.matrix > 0, FRUITS > 0)
