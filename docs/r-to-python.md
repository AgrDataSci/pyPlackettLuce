# From R to Python

Every exported function of PlackettLuce has a counterpart with the same
name. Dots in R names become underscores, and arguments keep their
names with the same change (`na.action` becomes `na_action`).

| R | Python |
|---|---|
| `as.rankings(x, input = "orderings")` | `as_rankings(x, input="orderings")` |
| `rankings(data, id, item, rank)` | `rankings(data, id, item, rank)` |
| `group(R, index)` | `group(R, index)` |
| `aggregate(R)`, `freq(A)` | `aggregate(R)`, `freq(A)` |
| `as.grouped_rankings(paircomp)` | `as_grouped_rankings(x, labels=...)` |
| `adjacency(R)`, `connectivity(R)` | `adjacency(R)`, `connectivity(R)` |
| `choices(R)`, `complete()`, `decode()` | `choices(R)`, `complete()`, `decode()` |
| `read.soc()`, `read.soi()`, `read.toc()`, `read.toi()` | `read_soc()`, `read_soi()`, `read_toc()`, `read_toi()` |
| `PlackettLuce(R, npseudo, normal, weights, start)` | `PlackettLuce(R, npseudo=, normal=, weights=, start=)` |
| `PlackettLuce(R, method = "BFGS", control = list(reltol = 1e-10))` | `PlackettLuce(R, method="BFGS", control={"gtol": 1e-10})`, with scipy options |
| `PlackettLuce(R, adherence = a)` | `PlackettLuce(R, adherence=a)`, one value per ranker |
| `PlackettLuce(G, gamma = list(shape = 10, rate = 10))`, `gamma = TRUE` | `PlackettLuce(G, gamma={"shape": 10, "rate": 10})`, `gamma=True`; estimates in `mod.adherence` |
| `vcov(mod, type = "observed")` | `vcov(mod, type="observed")` |
| `coef()`, `vcov()`, `summary()`, `itempar()` | the same, as functions or methods |
| `logLik()`, `deviance()`, `AIC()` | the same |
| `qvcalc(mod)` | `qvcalc(mod)`, with `.qvframe` and `.summary()` |
| `fitted()`, `simulate()`, `estfun()` | the same |
| `pladmm(R, ~ x1 + x2, data = features, rho = 8)` | `pladmm(R, "~ x1 + x2", data=features, rho=8)` |
| `res$pi`, `res$tilde_pi`, `res$x` | `res.pi`, `res.tilde_pi`, `res.x` |
| `predict(res, newdata, type = "itempar", se.fit = TRUE)` | `predict(res, newdata, type="itempar", se_fit=True)` |
| `anova(res)`, `anova(res0, res1)` | `anova(res)`, `anova(res0, res1)` |
| `pltree(G ~ x, data)` | `pltree("G ~ x", data)` with `data["G"] = list(G)` |
| `pltree(G ~ ., worth = ~ x, data = list(groups, features))` | `pltree("G ~ .", worth="~ x", data=[groups.assign(G=list(G)), features])` |
| `pltree(G ~ x, data, parm = c("A", "B"), ref = "C")` | `pltree("G ~ x", data, parm=["A", "B"], ref="C")`, or 1-based positions as in R |
| `predict(tree, type = "node")` | `predict(tree, type="node")` |
| `nodeids(tree, terminal = TRUE)` | `tree.nodeids(terminal=True)` |
| `tree[[i]]$node$info$object` | `tree.model(i)` |
| `data(beans)` | `datasets.beans()` |

Row and item positions given as numbers are 1-based, as in R, wherever R
takes them (`ref = 2`, `items = c(1, 2, 3)`). Python slicing of rankings
(`R[0:3]`) stays 0-based.

A grouped ranking sits in a data frame column as `d["G"] = list(G)` or
`d.assign(G=list(G))`, the Python counterpart of `cbind(G, d)` in R.
