"""Port of tests/testthat/test-pltree.R.

R compares pltree with psychotree's bttree (Bradley-Terry trees). Both
give the same results, which are stored from R as the reference.
"""
import numpy as np
import pytest

from pyplackettluce import (AIC, PlackettLuce, as_grouped_rankings, coef, itempar, logLik,
                            pltree, plfit, predict)
from conftest import LABELS, beans_rankings, topmodel


@pytest.fixture(scope="module")
def tm():
    pc, covar = topmodel()
    G = as_grouped_rankings(pc.to_numpy(), labels=LABELS)
    return pc, covar, G


def test_plfit_and_bt_model_agree(tm, ref):
    _, _, G = tm
    m = plfit(G, npseudo=0, ref="Anja", estfun=True, object=True)
    r = ref["topmodel_plfit"]
    assert np.allclose(m["coefficients"], r["coef"], atol=1e-6)
    assert np.allclose(m["estfun"], r["estfun"], atol=1e-6)
    assert m["objfun"] == pytest.approx(r["objfun"], rel=1e-9)


@pytest.fixture(scope="module")
def pl_tree(tm):
    _, covar, G = tm
    d = covar.assign(G=list(G))
    return pltree("G ~ .", data=d, npseudo=0, minsize=5, ref="Anja")


def test_pltree_and_bttree_agree(pl_tree, ref):
    r = ref["topmodel_tree"]
    assert pl_tree.nodeids(terminal=True) == r["nodeids"]
    assert np.allclose(itempar(pl_tree), r["itempar_bt"], atol=1e-6)
    assert np.allclose(itempar(pl_tree), r["itempar"], atol=1e-6)


def test_predict_works_for_itempar_rank_best_node(pl_tree, tm, ref):
    _, covar, _ = tm
    r = ref["topmodel_tree"]
    newdata = covar.iloc[:3]
    node = predict(pl_tree, type="node").astype(int).to_numpy()
    assert np.array_equal(node, r["node"])
    assert np.array_equal(predict(pl_tree, newdata=newdata, type="node").astype(int), r["node_new"])
    assert np.allclose(predict(pl_tree, newdata=newdata, type="itempar"), r["pred_itempar_new"],
                       atol=1e-6)
    assert np.allclose(predict(pl_tree, newdata=newdata, type="rank"), r["pred_rank_new"])
    assert list(predict(pl_tree, type="best")) == r["pred_best"]
    ip = itempar(pl_tree)
    pred = predict(pl_tree, type="itempar")
    assert np.allclose(ip.loc[[str(n) for n in node]].to_numpy(), pred.to_numpy())
    iplog = itempar(pl_tree, log=True)
    predlog = predict(pl_tree, type="itempar", log=True)
    assert np.allclose(iplog.loc[[str(n) for n in node]].to_numpy(), predlog.to_numpy())


def test_aic_pltree_works(pl_tree, tm, ref):
    _, covar, G = tm
    r = ref["topmodel_tree"]
    assert AIC(pl_tree) == pytest.approx(r["aic"], rel=1e-7)
    d = covar.assign(G=list(G))
    assert AIC(pl_tree, newdata=d) == pytest.approx(AIC(pl_tree), rel=1e-7)
    node = predict(pl_tree, type="node").to_numpy()
    sel = np.flatnonzero(node == "3")
    aic1 = AIC(pl_tree, newdata=d.iloc[sel])
    aic2 = -2 * pl_tree.model(3).loglik + 2 * logLik(pl_tree).df
    assert aic1 == pytest.approx(aic2, rel=1e-7)


def test_coef_pltree_with_log_false(pl_tree, ref):
    assert np.allclose(coef(pl_tree, log=False).to_numpy()[:, :6],
                       itempar(pl_tree, log=False).to_numpy())
    assert np.allclose(coef(pl_tree), ref["topmodel_tree"]["coef"], atol=1e-6)


@pytest.fixture(scope="module")
def beans_data():
    return beans_rankings()


def test_grouped_rankings_work_with_weights(beans_data, ref):
    b, R, G = beans_data
    weights = np.r_[np.full(177, 0.3), np.full(481, 2), np.full(184, 0.3)]
    m1 = PlackettLuce(G, weights=weights)
    m2 = PlackettLuce(R, weights=np.tile(weights, 4))
    assert np.allclose(coef(m1), coef(m2))
    assert m1.loglik == pytest.approx(m2.loglik)
    assert np.allclose(coef(m1), ref["beans_grouped_weighted"]["coef"], atol=1e-6)


def test_itempar_and_aic_pltree_with_weights(beans_data, ref):
    b, R, G = beans_data
    weights = np.r_[np.full(177, 0.3), np.full(481, 2), np.full(184, 0.3)]
    d = b.assign(G=list(G))
    tree = pltree("G ~ season", data=d, alpha=0.05, weights=weights)
    r = ref["beans_weighted_tree"]
    assert tree.nodeids(terminal=True) == r["nodeids"]
    assert np.allclose(itempar(tree), r["itempar"], atol=1e-6)
    assert AIC(tree) == pytest.approx(r["aic"], rel=1e-7)
    pred1 = predict(tree, newdata=d)
    pred2 = predict(tree)
    assert np.allclose(pred1, pred2)


def test_single_node_tree(beans_data, ref):
    b, R, G = beans_data
    d = b.assign(G=list(G))
    tree = pltree("G ~ maxTN", data=d, alpha=0)
    assert len(tree) == 1
    assert np.allclose(itempar(tree).to_numpy().ravel(), ref["beans_single_node"]["itempar"],
                       atol=1e-6)
    assert AIC(tree) == pytest.approx(ref["beans_single_node"]["aic"], rel=1e-7)
    assert AIC(tree, newdata=d) == pytest.approx(AIC(tree), rel=1e-7)


def test_fixed_adherence_is_refused_in_trees(beans_data):
    # estimated adherence in trees is tested in test_adherence.py
    b, R, G = beans_data
    d = b.assign(G=list(G))
    with pytest.raises(ValueError, match="adherence can not be fixed"):
        pltree("G ~ season", data=d, adherence=np.ones(len(G)))


# parm: instability tests on chosen parameters (mob_control(parm = ...)) ---

def _parm_tree(d, **kw):
    return pltree("G ~ season + year + maxTN", data=d, alpha=0.05, **kw)


def _check_parm_tree(tree, r):
    test = tree.info(1)["test"]
    assert np.allclose(test.loc["statistic"].to_numpy(dtype=float), r["statistic"], rtol=1e-5)
    assert np.allclose(test.loc["p.value"].to_numpy(dtype=float), r["p_value"], rtol=1e-5,
                       atol=1e-10)
    assert tree.nodeids(terminal=True) == r["nodeids"]
    assert np.allclose(itempar(tree), r["itempar"], atol=1e-6)


def test_parm_by_name_restricts_the_instability_tests(beans_data, ref):
    b, R, G = beans_data
    d = b.assign(G=list(G))
    r = ref["pltree_parm"]
    tree = _parm_tree(d, parm=["PM2 Don Rey", "SJC 730-79"], ref="Local")
    _check_parm_tree(tree, r["by_name"])
    # the tree over all parameters splits differently
    full = _parm_tree(d, ref="Local")
    _check_parm_tree(full, r["all"])
    assert not np.allclose(tree.info(1)["test"].to_numpy(dtype=float),
                           full.info(1)["test"].to_numpy(dtype=float))


def test_parm_by_position(beans_data, ref):
    b, R, G = beans_data
    d = b.assign(G=list(G))
    _check_parm_tree(_parm_tree(d, parm=[9, 10]), ref["pltree_parm"]["by_position"])


def test_parm_refuses_the_reference_and_unknown_names(beans_data):
    b, R, G = beans_data
    d = b.assign(G=list(G))
    with pytest.raises(ValueError):
        _parm_tree(d, parm=["Local"], ref="Local")
    with pytest.raises(ValueError):
        _parm_tree(d, parm=["not a variety"])
