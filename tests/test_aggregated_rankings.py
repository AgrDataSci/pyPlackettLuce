"""Port of tests/testthat/test-aggregated_rankings.R."""
import numpy as np
import pandas as pd

from pyplackettluce import aggregate, as_rankings

M = np.array([[1, 2, 0], [1, 2, 0], [1, 2, 0], [1, 2, 0],
              [1, 0, 2], [1, 0, 2], [2, 0, 1], [1, 0, 2],
              [0, 1, 2], [0, 2, 1], [0, 2, 1], [0, 1, 2]])
R = as_rankings(M, items=["a", "b", "c"])
dat = pd.DataFrame(M, columns=["a", "b", "c"])
ids = np.flatnonzero(~dat.duplicated().to_numpy())


def test_aggregate_counts_duplicate_rankings():
    A = aggregate(R)
    mat = A.ranking.matrix
    assert np.array_equal(mat, R[ids].matrix)
    agg = dat.groupby(["a", "b", "c"]).size().reset_index()
    # the same counts, matched by ranking
    for row, f in zip(mat, A.freq):
        match = agg[(agg.a == row[0]) & (agg.b == row[1]) & (agg.c == row[2])][0]
        assert f == match.iloc[0]


def test_aggregate_counts_unique_rankings():
    A = aggregate(R[ids])
    assert A.ranking == R[ids]
    assert np.array_equal(A.freq, np.ones(len(ids)))


def test_aggregate_reaggregates_if_required():
    A = aggregate(R)
    B = A[:, [1, 2]]
    expected = np.vstack([np.zeros(2, dtype=int), A.ranking.matrix[3:5, 1:]])
    assert np.array_equal(B.ranking.matrix, expected)
    assert np.array_equal(B.freq, [A.freq[:3].sum(), *A.freq[3:5]])
