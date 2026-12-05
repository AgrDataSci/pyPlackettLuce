"""Port of test-pltree-PLADMM.R: Plackett-Luce trees with a worth formula."""
import numpy as np
import pandas as pd
import pytest

from pyplackettluce import (AIC, as_grouped_rankings, as_rankings, coef, group, itempar,
                            pladmm, pltree, vcov)
from pyplackettluce.datasets import salad
from pyplackettluce.pladmm import convert_to_orderings, model_spec
from pyplackettluce.pltree import _pladmm_node_fit
from conftest import LABELS, topmodel

COEF_TOL = 1e-4


@pytest.fixture(scope="module")
def features():
    return pd.DataFrame({"salad": list("ABCD"), "acetic": [0.5, 0.5, 1, 0],
                         "gluconic": [0, 10, 0, 10]})


@pytest.fixture(scope="module")
def W(ref):
    return ref["pltree_worth"]


@pytest.fixture(scope="module")
def G():
    R = as_rankings(salad())
    return group(R, np.tile([1, 2], len(R) // 2))


def test_pladmm_mob_fit_works_salad(G, features):
    spec = model_spec("~ acetic + gluconic", features, items=G.items)
    spec["orderings"] = convert_to_orderings(G.rankings)
    mod1 = _pladmm_node_fit(G, spec, np.ones(G.n_groups), np.ones(G.n_groups), True,
                            {"rho": 8})
    mod2 = pladmm(salad(), "~ acetic + gluconic", data=features, rho=8)
    assert np.allclose(mod1["theta"], coef(mod2), atol=1e-12)
    assert mod1["objfun"] == pytest.approx(-float(mod2.logLik()))
    # scores of each group are the sums over its rankings
    per = mod2.estfun().to_numpy()
    assert np.allclose(mod1["estfun"], [per[0::2].sum(axis=0), per[1::2].sum(axis=0)])


def test_pltree_works_with_worth_formula_1_node_salad(G, features, W):
    r = W["one_node"]
    zvar = pd.DataFrame({"z1": r["z1"], "z2": r["z2"]}).assign(G=list(G))
    mod1 = pltree("G ~ .", worth="~ acetic + gluconic", data=[zvar, features], rho=8)
    mod2 = pladmm(salad(), "~ acetic + gluconic", data=features, rho=8)
    assert len(mod1) == 1
    assert np.allclose(coef(mod1), coef(mod2), atol=1e-12)
    assert np.allclose(itempar(mod1).to_numpy().ravel(), itempar(mod2), atol=1e-12)
    assert np.allclose(vcov(mod1)[1], vcov(mod2), atol=1e-12)
    assert AIC(mod1) == pytest.approx(AIC(mod2), rel=1e-12)
    assert np.allclose(coef(mod1), r["coef"], atol=1e-10)
    assert AIC(mod1) == pytest.approx(r["aic"], rel=1e-10)


def test_pltree_works_with_worth_formula_and_weights_1_node_salad(G, features, W):
    r = W["weighted"]
    zvar = pd.DataFrame({"z1": W["one_node"]["z1"], "z2": W["one_node"]["z2"]}).assign(G=list(G))
    w = [0.2, 0.6]
    mod1 = pltree("G ~ .", worth="~ acetic + gluconic", data=[zvar, features], weights=w,
                  rho=1)
    mod2 = pladmm(salad(), "~ acetic + gluconic", data=features,
                  weights=np.tile(w, len(salad()) // 2), rho=1)
    assert np.allclose(coef(mod1), coef(mod2), atol=1e-12)
    assert np.allclose(itempar(mod1).to_numpy().ravel(), itempar(mod2), atol=1e-12)
    assert np.allclose(vcov(mod1)[1], vcov(mod2), atol=1e-12)
    assert AIC(mod1) == pytest.approx(AIC(mod2), rel=1e-12)
    assert np.allclose(coef(mod1), r["coef"], atol=1e-10)
    assert np.allclose(vcov(mod1)[1], r["vcov"], atol=1e-10)
    assert AIC(mod1) == pytest.approx(r["aic"], rel=1e-10)


def test_pltree_with_worth_formula_and_bttree_agree_topmodel2007(W):
    pc, covar = topmodel()
    G = as_grouped_rankings(pc.to_numpy(), labels=LABELS)
    models = pd.DataFrame({"models": pd.Categorical(LABELS, categories=LABELS)})
    pl_tree = pltree("G ~ .", worth="~ models", data=[covar.assign(G=list(G)), models],
                     minsize=30, rho=1)
    r = W["topmodel_bt"]
    assert np.allclose(itempar(pl_tree), r["itempar"], atol=COEF_TOL)
    assert np.array_equal(pl_tree.predict(type="node").astype(int), r["node"])
    ip = pl_tree.predict(type="itempar")
    node = pl_tree.predict(type="node").to_numpy()
    tab = itempar(pl_tree)
    assert np.allclose(ip.to_numpy(), tab.loc[node].to_numpy())
    new = [covar.iloc[:3], models]
    assert np.allclose(pl_tree.predict(new, type="itempar").to_numpy(), ip.iloc[:3].to_numpy())
    assert list(pl_tree.predict(type="best")) == [tab.columns[np.argmax(tab.loc[n])]
                                                  for n in node]
    # the same tree as R's pltree(G ~ ., worth = ~ models), which takes about
    # half a minute in R
    r = W["topmodel_pl"]
    assert np.allclose(itempar(pl_tree), r["itempar"], atol=1e-10)
    assert np.allclose(coef(pl_tree), r["coef"], atol=1e-10)
    assert float(pl_tree.logLik()) == pytest.approx(r["loglik"], rel=1e-10)
    assert AIC(pl_tree) == pytest.approx(r["aic"], rel=1e-10)
    assert np.allclose(pl_tree.predict(type="itempar", log=True), r["itempar_log"], atol=1e-10)
    assert np.allclose(pl_tree.predict(new, type="itempar"), r["itempar_new"], atol=1e-10)
    assert np.array_equal(pl_tree.predict(new, type="rank").to_numpy(), r["rank_new"])
    assert list(pl_tree.predict(type="best")) == r["best"]
    assert list(pl_tree.predict(new, type="best")) == r["best_new"]
    assert list(pl_tree.predict(new, type="node").astype(int)) == r["node_new"]


@pytest.fixture(scope="module")
def two_node(W, features):
    r = W["two_node"]
    R2 = as_rankings(salad().iloc[:, :3])
    G2 = group(R2, np.tile(np.arange(1, 9), len(R2) // 8))
    zvar = pd.DataFrame({"z1": r["z1"], "z2": r["z2"]}).assign(G=list(G2))
    mod1 = pltree("G ~ .", worth="~ acetic + gluconic", data=[zvar, features.iloc[:3]],
                  rho=1, minsize=4, alpha=0.8)
    new_r = pd.concat([salad().iloc[1:3, :3].assign(D=0), salad().iloc[4:6]])
    G_new = group(as_rankings(new_r), [1, 1, 2, 2])
    zvar_new = pd.concat([zvar.iloc[[0], :2], pd.DataFrame({"z1": [0.0], "z2": [1]})])
    newdata = [zvar_new.reset_index(drop=True).assign(G=list(G_new)), features]
    return mod1, zvar, newdata, r


def test_two_node_tree_matches_r(two_node):
    mod1, _, _, r = two_node
    assert mod1.nodeids(terminal=True) == r["nodeids"]
    assert np.allclose(coef(mod1), r["coef"], atol=1e-10)
    assert float(mod1.logLik()) == pytest.approx(r["loglik"], rel=1e-10)
    assert mod1.logLik().df == r["df"]
    assert mod1.node(1).info["p_value"] == pytest.approx(r["pvalue"], rel=1e-8)
    assert list(mod1.predict(type="node").astype(int)) == r["node"]


def test_predict_pltree_works_for_type_node_salad(two_node):
    mod1, _, newdata, _ = two_node
    assert mod1.predict(newdata, type="node").to_dict() == {"1": "3", "2": "2"}


def test_predict_pltree_works_for_type_itempar_salad(two_node, features):
    mod1, _, newdata, r = two_node
    node = mod1.predict(newdata, type="node").astype(int).to_numpy()
    X = model_spec("~ acetic + gluconic", features)["x"].to_numpy()
    alpha = np.exp(coef(mod1).to_numpy() @ X.T)
    alpha = alpha / alpha.sum(axis=1, keepdims=True)
    rows = [mod1.nodeids(terminal=True).index(n) for n in node]
    pred = mod1.predict(newdata, type="itempar")
    assert np.allclose(pred, alpha[rows])
    assert np.allclose(pred, r["itempar_new"], atol=1e-10)
    pred = mod1.predict(newdata, type="itempar", log=True)
    la = np.log(alpha[rows])
    assert np.allclose(pred, la - la.mean(axis=1, keepdims=True))
    assert np.allclose(pred, r["itempar_new_log"], atol=1e-10)


def test_predict_pltree_works_for_type_rank_salad(two_node):
    mod1, _, newdata, r = two_node
    assert np.array_equal(mod1.predict(newdata, type="rank").to_numpy(), r["rank_new"])


def test_predict_pltree_works_for_type_best_salad(two_node):
    mod1, _, newdata, _ = two_node
    assert mod1.predict(type="best").to_dict() == {str(i): "B" for i in range(1, 9)}
    assert mod1.predict(newdata, type="best").to_dict() == {"1": "2", "2": "2"}


def test_aic_pltree_works_salad(two_node, features):
    mod1, zvar, _, r = two_node
    assert mod1.AIC(newdata=[zvar, features.iloc[:3]]) == pytest.approx(mod1.AIC())
    assert mod1.AIC(newdata=[zvar, features.iloc[:3]]) == pytest.approx(r["aic_new"])
    old = mod1.predict(type="node").to_numpy()
    aic1 = mod1.AIC(newdata=[zvar[old == "3"].drop(columns="z1"), features.iloc[:3]])
    aic2 = -2 * float(mod1.model(3).logLik()) + 2 * mod1.logLik().df
    assert aic1 == pytest.approx(aic2)
    assert aic1 == pytest.approx(r["aic_node3"])


def test_worth_needs_two_data_frames(G, features):
    zvar = pd.DataFrame({"z": np.arange(G.n_groups)}).assign(G=list(G))
    with pytest.raises(ValueError, match="two data frames"):
        pltree("G ~ z", worth="~ acetic", data=zvar)
