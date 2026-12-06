# Plackett-Luce models in Python

This vignette follows the Overview vignette of the R package PlackettLuce
(Turner, Kosmidis, Firth and van Etten) and runs each example with
pyplackettluce. The numbers match the R output printed in that vignette.
A section on item covariates follows the examples of `pladmm`.

## Netflix rankings (README of the R package)

```python
from pyplackettluce import PlackettLuce, as_rankings, coef, qvcalc, read_soc, summary
from pyplackettluce.datasets import extdata

netflix = read_soc(extdata("netflix.soc"))
items = [netflix.attrs["items"][str(k)] for k in range(1, 5)]
R = as_rankings(netflix.iloc[:, 1:].to_numpy().tolist(), input="orderings", items=items)
mod = PlackettLuce(R, weights=netflix["Freq"])
coef(mod, log=False)
summary(mod)
qv = qvcalc(mod)
qv.summary()
```

## Paired comparisons with ties (pudding)

Davidson (1970) compared six chocolate puddings in pairs, with ties.
Each comparison becomes an ordering of two items, and a tie becomes an
ordering with both items in first place.

```python
import numpy as np
from pyplackettluce.datasets import pudding

p = pudding()
i_wins = [[i, j] for i, j in zip(p["i"], p["j"])]
j_wins = [[j, i] for i, j in zip(p["i"], p["j"])]
ties = [[[i, j], None] for i, j in zip(p["i"], p["j"])]
R = as_rankings(i_wins + j_wins + ties, input="orderings")
w = np.r_[p["w_ij"], p["w_ji"], p["t_ij"]]
# stop after seven iterations, as Davidson (1970) did; this warns that
# the iterations have not converged
mod = PlackettLuce(R, weights=w, npseudo=0, maxit=7)
coef(mod, log=False)
summary(mod)
summary(mod, ref=None)
qv = qvcalc(mod)
qv.summary()
```

Iterative scaling follows R step by step, so the estimates after seven
iterations equal those printed in the R vignette.

## Disconnected networks and pseudo-rankings

```python
from pyplackettluce import adjacency, connectivity

R = as_rankings(np.array([[1, 2, 0, 0],
                          [2, 0, 1, 0],
                          [1, 0, 0, 2],
                          [2, 1, 0, 0],
                          [0, 1, 2, 0]]), items=list("ABCD"))
A = adjacency(R)
connectivity(A)

# item D always loses: drop it for maximum likelihood
R2 = R[:, ["A", "B", "C"]]
summary(PlackettLuce(R2, npseudo=0))

# or keep it with pseudo-rankings against a hypothetical item
coef(PlackettLuce(R))
```

## NASCAR, many items in each ranking

```python
from pyplackettluce.datasets import nascar

df = nascar()
R = as_rankings(df, input="orderings", items=df.attrs["drivers"])

# drivers 84 to 87 never beat anyone: maximum likelihood without them
mod = PlackettLuce(R[:, list(range(83))], npseudo=0)

# with pseudo-rankings all 87 drivers are estimable
mod2 = PlackettLuce(R)
summary(mod2).coefficients.iloc[83:87]
```

## Item covariates (salad)

Judges ranked four salad dressings by tartness. The log-worth of each
dressing is a linear function of its acetic and gluconic acid content,
fitted by ADMM with `pladmm`, as in the help page of `pladmm` in R.

```python
import pandas as pd
from pyplackettluce import group, itempar, pladmm, pltree
from pyplackettluce.datasets import salad

features = pd.DataFrame({"salad": list("ABCD"),
                         "acetic": [0.5, 0.5, 1, 0],
                         "gluconic": [0, 10, 0, 10]})
res = pladmm(salad(), "~ acetic + gluconic", data=features, rho=8)
coef(res)
summary(res)
res.pi        # worth from the last ADMM step
res.tilde_pi  # worth predicted by the linear function
itempar(res)
```

A worth formula also goes into a tree. `data` is then a list of the
grouped data and the item covariates, one row per item.

```python
G = group(as_rankings(salad()), index=np.tile([1, 2], len(salad()) // 2))
judges = pd.DataFrame({"z": np.random.default_rng(1).normal(size=2)})
tree_w = pltree("G ~ z", worth="~ acetic + gluconic",
                data=[judges.assign(G=list(G)), features], rho=8)
coef(tree_w)
```

## Plackett-Luce trees (beans)

Farmers in Nicaragua ranked three of ten bean varieties and compared each
with their local variety. A grouped ranking holds the four rankings of
each farmer, and the tree splits farmers by season, year and night
temperature.

```python
import pandas as pd
from pyplackettluce import complete, decode, group, pltree, rbind
from pyplackettluce.datasets import beans

b = beans()
b["middle"] = complete(b[["best", "worst"]], items=["A", "B", "C"])
order3 = decode(b[["best", "middle", "worst"]],
                items=b[["variety_a", "variety_b", "variety_c"]], code=["A", "B", "C"])
outcome = pd.concat([b["var_a"], b["var_b"], b["var_c"]]).to_numpy()
trial = pd.concat([b["variety_a"], b["variety_b"], b["variety_c"]]).to_numpy()
order2 = pd.DataFrame({"Winner": np.where(outcome == "Worse", "Local", trial),
                       "Loser": np.where(outcome == "Worse", trial, "Local")})
R = rbind(as_rankings(order3, input="orderings"), as_rankings(order2, input="orderings"))

n = len(b)
G = group(R, index=np.tile(np.arange(1, n + 1), 4))
d = b[["season", "year", "maxTN"]].assign(year=lambda x: pd.Categorical(x["year"].astype(int)))
d["G"] = list(G)
tree = pltree("G ~ .", data=d, minsize=0.05 * n, maxdepth=3)
tree
```

The tree splits on night temperature at 18.7175 and then on season, as in
R, with the same coefficients in each node.

```python
import matplotlib
matplotlib.use("Agg")
tree.plot()
```
