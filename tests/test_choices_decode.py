"""The examples of ?choices, ?complete, ?decode and rbind(), with the output
of PlackettLuce 0.4.5 in R."""
import numpy as np
import pandas as pd

from pyplackettluce import as_rankings, choices, complete, decode, rbind
from conftest import FRUITS, FRUIT_NAMES

R = as_rankings(FRUITS, items=FRUIT_NAMES)


def test_choices_with_names():
    ch = choices(R, names=True)
    assert [list(c) for c in ch["choices"][:8]] == [
        ["apple"], ["banana"], ["banana"], ["orange"], ["pear"], ["apple"],
        ["banana", "orange", "pear"], ["apple"]]
    assert list(ch["alternatives"][2]) == ["apple", "banana", "orange", "pear"]
    assert list(ch["ranking"][:8]) == [1, 1, 2, 2, 2, 2, 3, 3]
    assert ch.attrs["objects"] == FRUIT_NAMES


def test_choices_coded():
    ch = choices(R, names=False)
    assert [list(c) for c in ch["choices"][:2]] == [[1], [2]]
    assert [list(c) for c in ch["alternatives"][:2]] == [[1, 2], [2]]


def test_complete_best_worst():
    o = pd.DataFrame({"best": ["A", "B", "A"], "worst": ["C", "C", None]})
    assert complete(o, items=["A", "B", "C"]) == [["B"], ["A"], ["B", "C"]]


def test_decode_per_row_items():
    o = pd.DataFrame({"Rank1": ["A", "B"], "Rank2": ["C", "A"], "Rank3": ["B", None]})
    it = pd.DataFrame({"A": ["banana", "apple"], "B": ["orange", "pear"],
                       "C": ["apple", None]})
    d = decode(o, it)
    assert d.iloc[0].tolist() == ["banana", "apple", "orange"]
    assert d.iloc[1, :2].tolist() == ["pear", "apple"] and pd.isna(d.iloc[1, 2])


def test_decode_ties_and_numeric_codes():
    o = pd.DataFrame({"Rank1": [1, 3], "Rank2": [[2, 3], 2], "Rank3": [None, 1]})
    it = pd.DataFrame({"A": ["banana", "apple"], "B": ["orange", "pear"],
                       "C": ["apple", "orange"]})
    d = decode(o, it)
    assert d.iloc[0, 0] == "banana" and list(d.iloc[0, 1]) == ["orange", "apple"]
    assert d.iloc[1].tolist() == ["orange", "pear", "apple"]


def test_decode_same_items_for_every_ordering():
    # a named vector in R: names are the codes, values the items
    o = pd.DataFrame({"Rank1": [1, 3], "Rank2": [[2, 3], 2], "Rank3": [None, 1]})
    for items in ({"A": "banana", "B": "orange", "C": "pear"},
                  pd.Series(["banana", "orange", "pear"], index=["A", "B", "C"]),
                  ["banana", "orange", "pear"]):
        d = decode(o, items)
        assert d.iloc[0, 0] == "banana" and list(d.iloc[0, 1]) == ["orange", "pear"]
        assert d.iloc[1].tolist() == ["pear", "orange", "banana"]
    # text codes take the names of the dict or Series
    o = pd.DataFrame({"Rank1": ["A", "C"], "Rank2": ["B", "A"]})
    for items in ({"A": "banana", "B": "orange", "C": "pear"},
                  pd.Series(["banana", "orange", "pear"], index=["A", "B", "C"])):
        assert decode(o, items).to_numpy().tolist() == [["banana", "orange"],
                                                         ["pear", "banana"]]


def test_rbind_aligns_items():
    m = R.matrix
    R1 = as_rankings(m[:3], items=FRUIT_NAMES)
    order = [1, 0, 2, 3]
    R2 = as_rankings(m[3:6][:, order], items=[FRUIT_NAMES[i] for i in order])
    x = rbind(R1, R2)
    assert list(x.items) == FRUIT_NAMES
    assert np.array_equal(x.matrix, FRUITS)
