"""Port of tests/testthat/test-weights.R."""
import numpy as np
import pytest

from pyplackettluce import (PlackettLuce, aggregate, as_grouped_rankings, as_rankings, coef,
                            itempar, logLik, pltree, vcov)
from pyplackettluce.datasets import pudding
from conftest import LABELS, topmodel


def pudding_expanded():
    p = pudding()
    rows = []
    for _, r in p.iterrows():
        m = np.zeros((int(r.r_ij), 6), dtype=int)
        a = np.repeat([1, 2, 1], [r.w_ij, r.w_ji, r.t_ij])
        b = np.repeat([2, 1, 1], [r.w_ij, r.w_ji, r.t_ij])
        m[:, int(r.i) - 1] = a
        m[:, int(r.j) - 1] = b
        rows.append(m)
    return np.vstack(rows)


def test_fit_is_the_same_for_aggregated_data_pudding(ref):
    R = pudding_expanded()
    A = aggregate(as_rankings(R))
    m0 = PlackettLuce(R, npseudo=0)
    m1 = PlackettLuce(A.ranking, weights=A.freq, npseudo=0)
    assert np.allclose(coef(m0), coef(m1), atol=1e-6)
    assert float(logLik(m0)) == pytest.approx(float(logLik(m1)), rel=1e-7)
    assert np.allclose(vcov(m0), vcov(m1), atol=1e-8)
    # and matches the fit to the pudding data in orderings form
    assert np.allclose(coef(m1), ref["pudding"]["coef"], atol=1e-6)


def test_fit_is_the_same_for_aggregated_data_netflix():
    from pyplackettluce import read_soc
    from pyplackettluce.datasets import extdata

    nf = read_soc(extdata("netflix.soc"))
    orders = nf.iloc[:, 1:].to_numpy().tolist()
    w = nf["Freq"].to_numpy()
    R = as_rankings([orders[i] for i in np.repeat(np.arange(len(orders)), w.astype(int))],
                    input="orderings")
    R2 = as_rankings(orders, input="orderings")
    m0 = PlackettLuce(R, npseudo=0)
    m1 = PlackettLuce(R2, weights=w, npseudo=0)
    assert np.allclose(coef(m0), coef(m1), atol=1e-6)
    assert float(logLik(m0)) == pytest.approx(float(logLik(m1)), rel=1e-7)
    assert np.allclose(vcov(m0), vcov(m1), atol=1e-8)


def test_weights_topmodel2007(ref):
    pc, covar = topmodel()
    G = as_grouped_rankings(pc.to_numpy(), labels=LABELS)
    w = np.ones(len(pc))
    w[:5] = 2
    m4 = PlackettLuce(G, weights=w, npseudo=0)
    r = ref["topmodel_weighted"]
    assert np.allclose(coef(m4), r["coef"], atol=1e-6)
    assert float(logLik(m4)) == pytest.approx(r["loglik"], rel=1e-7)
    # weights work for pltree with alpha = 0 (no split)
    d = covar.assign(G=list(G))
    tree = pltree("G ~ gender + age + q1 + q2 + q3", data=d, minsize=5, weights=w,
                  alpha=0, npseudo=0)
    assert np.allclose(coef(tree), coef(m4), atol=1e-6)
    assert float(logLik(tree)) == pytest.approx(float(logLik(m4)), rel=1e-7)
