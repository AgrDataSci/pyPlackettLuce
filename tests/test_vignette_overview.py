"""The examples of the Overview vignette and the README of the R package,
checked against the output printed by R."""
import numpy as np
import pandas as pd
import pytest

from pyplackettluce import (PlackettLuce, as_rankings, coef, itempar, logLik, pltree,
                            qvcalc, read_soc, summary, vcov)
from pyplackettluce.datasets import extdata, nascar, pudding
from conftest import beans_rankings


def test_readme_netflix(ref):
    nf = read_soc(extdata("netflix.soc"))
    items = [nf.attrs["items"][str(k)] for k in range(1, 5)]
    R = as_rankings(nf.iloc[:, 1:].to_numpy().tolist(), input="orderings",
                    items=items)
    # numeric codes with names: columns follow the code order
    mod = PlackettLuce(R, weights=nf["Freq"])
    assert np.allclose(coef(mod, log=False), [0.2306285, 0.4510655, 0.1684719, 0.1498342],
                       atol=5e-8)
    s = summary(mod).coefficients
    assert np.allclose(s["Estimate"], [0, 0.67080, -0.31404, -0.43128], atol=5e-6)
    assert np.allclose(s["Std. Error"].to_numpy()[1:], [0.07472, 0.07593, 0.07489], atol=5e-6)
    assert round(mod.deviance(), 1) == 3493.5
    assert mod.df_residual == 3525
    assert np.allclose(qvcalc(mod).qvframe, ref["netflix"]["qvframe"], atol=1e-6)


def test_pudding():
    p = pudding()
    rows = [[i, j] for i, j in zip(p["i"], p["j"])]
    rows += [[j, i] for i, j in zip(p["i"], p["j"])]
    rows += [[[i, j], None] for i, j in zip(p["i"], p["j"])]
    R = as_rankings(rows, input="orderings")
    w = np.r_[p["w_ij"], p["w_ji"], p["t_ij"]]
    # R stops at maxit = 7 here, as Davidson (1970), and so does the port
    with pytest.warns(UserWarning, match="not converged"):
        mod = PlackettLuce(R, weights=w, npseudo=0, maxit=7)
    assert np.allclose(coef(mod, log=False),
                       [0.1388005, 0.1729985, 0.1617420, 0.1653930, 0.1586805, 0.2023855,
                        0.7468147], atol=5e-8)
    s = summary(mod).coefficients
    assert np.allclose(s["Std. Error"].to_numpy()[1:],
                       [0.1872, 0.1935, 0.1882, 0.1927, 0.1924, 0.0825], atol=5e-5)
    s0 = summary(mod, ref=None).coefficients
    assert np.allclose(s0["Std. Error"],
                       [0.121949, 0.121818, 0.126823, 0.122003, 0.127054, 0.126594, 0.082499],
                       atol=5e-7)
    assert round(mod.deviance(), 1) == 1619.4
    assert mod.df_residual == 1484
    qv = qvcalc(mod)
    assert np.allclose(qv.qvframe["quasiSE"],
                       [0.1328950, 0.1327373, 0.1395740, 0.1330240, 0.1399253, 0.1392047],
                       atol=5e-7)
    assert np.allclose(np.round(100 * qv.worst_errors(), 1), [-1.7, 1.7])


def test_toy_disconnected_network(ref):
    R = as_rankings(np.array([[1, 2, 0, 0], [2, 0, 1, 0], [1, 0, 0, 2],
                              [2, 1, 0, 0], [0, 1, 2, 0]]), items=list("ABCD"))
    mod = PlackettLuce(R[:, [0, 1, 2]], npseudo=0)
    s = summary(mod)
    assert np.allclose(s.coefficients["Estimate"], [0, 0.8392, 0.4196], atol=5e-5)
    assert np.allclose(s.coefficients["Std. Error"].to_numpy()[1:], [1.3596, 1.5973], atol=5e-5)
    assert round(s.deviance, 4) == 5.1356
    assert s.df_residual == 2
    mod2 = PlackettLuce(R)
    assert np.allclose(coef(mod2), [0, 0.5184185, 0.1354707, -1.1537565], atol=5e-7)


def test_nascar(ref):
    df = nascar()
    R = as_rankings(df, input="orderings", items=df.attrs["drivers"])
    mod = PlackettLuce(R[:, list(range(83))], npseudo=0)
    assert np.allclose(coef(mod), ref["nascar83"]["coef"], atol=1e-6)
    mod2 = PlackettLuce(R)
    assert np.allclose(coef(mod2), ref["nascar"]["coef"], atol=1e-6)
    s = summary(mod2).coefficients.iloc[83:87]
    assert np.allclose(s["Estimate"], [-2.171065, -1.744754, -1.590764, -1.768629], atol=5e-7)
    assert np.allclose(s["Std. Error"], [1.812994, 1.855365, 1.881708, 1.904871], atol=5e-7)


@pytest.mark.slow
def test_beans_tree(ref):
    b, R, G = beans_rankings()
    d = b[["season", "year", "maxTN"]].copy()
    d["year"] = pd.Categorical(d["year"].astype(int))
    d["G"] = list(G)
    tree = pltree("G ~ .", data=d, minsize=0.05 * len(b), maxdepth=3)
    r = ref["beans_vignette_tree"]
    assert tree.nodeids(terminal=True) == r["nodeids"]
    assert np.allclose(coef(tree), r["coef"], atol=1e-6)
    assert float(logLik(tree)) == pytest.approx(r["loglik"], rel=1e-9)
