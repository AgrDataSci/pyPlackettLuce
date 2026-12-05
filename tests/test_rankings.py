"""Port of tests/testthat/test-rankings.R."""
import numpy as np

from pyplackettluce import as_grouped_rankings, as_rankings, group

R = as_rankings(np.array([[1, 2, 0, 0],
                          [0, 2, 1, 0],
                          [0, 0, 1, 2],
                          [2, 1, 0, 0],
                          [0, 1, 2, 3]]))
G = group(R, [1, 1, 1, 2, 2])


def test_grouped_rankings_allows_replicates():
    # ].grouped_rankings allows replicates [fake partial rankings]
    out = G[[1, 0, 0]].format(max=3)
    assert out == ["2 > 1, 2 > 3 > 4", "1 > 2, 3 > 2, 3 > 4", "1 > 2, 3 > 2, 3 > 4"]


def test_conversion_of_paircomp():
    pc = np.array([[1, 1, 1],
                   [1, 1, -1],
                   [1, -1, -1],
                   [1, 1, 1]])
    res = as_grouped_rankings(pc, labels=["a", "b", "c"])
    R2 = as_rankings(np.array([[1, 2, 0], [1, 2, 0], [1, 2, 0], [1, 2, 0],
                               [1, 0, 2], [1, 0, 2], [2, 0, 1], [1, 0, 2],
                               [0, 1, 2], [0, 2, 1], [0, 2, 1], [0, 1, 2]]),
                     items=["a", "b", "c"])
    res2 = group(R2, np.tile([1, 2, 3, 4], 3))
    assert res.rankings == res2.rankings
    assert np.array_equal(res.index, res2.index)


def test_orderings_and_dense_recoding():
    O = as_rankings([["b", "a", None], ["a", "c", "b"]], input="orderings")
    assert O.items == ["a", "b", "c"]
    assert O.matrix.tolist() == [[2, 1, 0], [1, 3, 2]]
    D = as_rankings(np.array([[5, 0, 9], [3, 0, 0]]), verbose=False)
    assert D.matrix.tolist() == [[1, 0, 2], [0, 0, 0]]


def test_orderings_with_ties():
    O = as_rankings([[["a", "b"], "c"]], input="orderings")
    assert O.matrix.tolist() == [[1, 1, 2]]
    assert O.format() == ["a = b > c"]
