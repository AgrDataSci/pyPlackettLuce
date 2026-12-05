"""Shared data for the tests, mirroring tests/testthat/helper.R and the data
built at the top of each R test file."""
import json
import pathlib

import numpy as np
import pandas as pd
import pytest

from pyplackettluce import as_rankings, complete, decode, group, rbind
from pyplackettluce.datasets import beans

FIX = pathlib.Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def ref():
    """Values computed with the R package PlackettLuce 0.4.5
    (tests/fixtures/make_fixtures.R)."""
    with open(FIX / "r_reference.json") as f:
        return json.load(f)


FRUITS = np.array([[1, 2, 0, 0],
                   [4, 1, 2, 3],
                   [2, 1, 1, 1],
                   [1, 2, 3, 0],
                   [2, 1, 1, 0],
                   [1, 0, 3, 2]])
FRUIT_NAMES = ["apple", "banana", "orange", "pear"]


@pytest.fixture
def fruits():
    return as_rankings(FRUITS, items=FRUIT_NAMES)


def beans_rankings():
    """Rankings from the beans data, as in example("beans") in R."""
    b = beans()
    b["middle"] = complete(b[["best", "worst"]], items=["A", "B", "C"])
    order3 = decode(b[["best", "middle", "worst"]],
                    items=b[["variety_a", "variety_b", "variety_c"]], code=["A", "B", "C"])
    outcome = pd.concat([b["var_a"], b["var_b"], b["var_c"]]).to_numpy()
    trial = pd.concat([b["variety_a"], b["variety_b"], b["variety_c"]]).to_numpy()
    order2 = pd.DataFrame({"Winner": np.where(outcome == "Worse", "Local", trial),
                           "Loser": np.where(outcome == "Worse", trial, "Local")})
    R = rbind(as_rankings(order3, input="orderings"), as_rankings(order2, input="orderings"))
    G = group(R, np.tile(np.arange(1, len(b) + 1), 4))
    return b, R, G


def topmodel():
    """Topmodel2007 from psychotree, as paired comparisons and covariates."""
    df = pd.read_csv(FIX / "topmodel2007.csv")
    pc = df.iloc[:, :15]
    covar = df.iloc[:, 15:].copy()
    for c in ["gender", "q1", "q2", "q3"]:
        levels = ["male", "female"] if c == "gender" else ["yes", "no"]
        covar[c] = pd.Categorical(covar[c], categories=levels)
    return pc, covar


LABELS = ["Barbara", "Anni", "Hana", "Fiona", "Mandy", "Anja"]
