"""Port of tests/testthat/test-networks.R."""
import numpy as np

from pyplackettluce import adjacency, as_rankings, connectivity

X = np.array([[1, 2, 3, 4],
              [1, 3, 2, 4]])


def test_disconnected_network_throws_a_message(capsys):
    connectivity(as_rankings(X))
    assert "Network of items is not strongly connected" in capsys.readouterr().err


def test_adjacency_matrix_gives_weighted_counts():
    adj1 = adjacency(X)
    adj2 = adjacency(X, weights=[1, 0])
    adj3 = adjacency(X, weights=[0, 1])
    assert np.array_equal(adj1.to_numpy(), (adj2 + adj3).to_numpy())


def test_toy_network_overview_vignette(ref):
    R = as_rankings(np.array([[1, 2, 0, 0], [2, 0, 1, 0], [1, 0, 0, 2],
                              [2, 1, 0, 0], [0, 1, 2, 0]]), items=list("ABCD"))
    A = adjacency(R)
    assert np.array_equal(A.to_numpy(), ref["toy"]["adjacency"])
    conn = connectivity(A, verbose=False)
    assert conn["no"] == ref["toy"]["no"]
    assert list(conn["membership"]) == ref["toy"]["membership"]
