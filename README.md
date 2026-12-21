# pyPlackettLuce

<!-- badges: start -->
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25199531.svg)](https://doi.org/10.5281/zenodo.25199531)
[![tests](https://github.com/AgrDataSci/pyPlackettLuce/actions/workflows/tests.yml/badge.svg)](https://github.com/AgrDataSci/pyPlackettLuce/actions/workflows/tests.yml)
[![Project Status: WIP](https://www.repostatus.org/badges/latest/wip.svg)](https://www.repostatus.org/#wip)
[![Lifecycle: experimental](https://img.shields.io/badge/lifecycle-experimental-orange.svg)](https://lifecycle.r-lib.org/articles/stages.html#experimental)
[![License: GPL-3](https://img.shields.io/badge/license-GPL--3-blue.svg)](LICENSE)
<!-- badges: end -->

Plackett-Luce models for rankings in Python, with ties, partial rankings, pseudo-rankings, item covariates and Plackett-Luce trees.

## A port of the R package PlackettLuce

pyPlackettLuce mirrors the R package [PlackettLuce](https://github.com/hturner/PlackettLuce) version 0.4.5. Functions, arguments, defaults and results follow the R package, so R code translates line by line. The tests are those of the R package, run against values computed in R.

The model, the methods and the original code are the work of **Heather Turner, Ioannis Kosmidis, David Firth and Jacob van Etten**. The Plackett-Luce trees rest on model-based recursive partitioning by **Achim Zeileis, Torsten Hothorn and Kurt Hornik** in the R package partykit, and the quasi-variances on the R package qvcalc by **David Firth**. Please cite their work when you use this package.

> Turner, H. L., van Etten, J., Firth, D. and Kosmidis, I. (2020). Modelling rankings in R: the PlackettLuce package. *Computational Statistics*, 35, 1027-1057. <https://doi.org/10.1007/s00180-020-00959-3>

pyPlackettLuce is part of the analysis layer of [maniva](https://github.com/AgrDataSci/maniva), an open commons for agricultural research. It lets people and AI agents that cannot run R analyse tricot data in Python.

Cite this port as

> de Sousa, K. (2026). pyPlackettLuce. Plackett-Luce models for rankings in Python. Version 0.4.5.1. Zenodo. <https://doi.org/10.5281/zenodo.25199531>

## Install

```bash
pip install git+https://github.com/AgrDataSci/pyPlackettLuce
```

It needs numpy, scipy and pandas, and matplotlib for plots.

## Use

```python
import numpy as np
from pyplackettluce import PlackettLuce, as_rankings, coef, summary, qvcalc

R = as_rankings(np.array([[1, 2, 0, 0],
                          [4, 1, 2, 3],
                          [2, 1, 1, 1],
                          [1, 2, 3, 0],
                          [2, 1, 1, 0],
                          [1, 0, 3, 2]]),
                items=["apple", "banana", "orange", "pear"])

mod = PlackettLuce(R)
coef(mod)              # log-worths, first item as reference
coef(mod, log=False)   # worths that sum to one
summary(mod)
qvcalc(mod).qvframe
```

Trees take grouped rankings in a data frame column, as `cbind(G, data)` does in R.

```python
import pandas as pd
from pyplackettluce import group, pltree

G = group(R, index=[1, 1, 2, 2, 3, 3])
d = pd.DataFrame({"x": [1, 2, 3]}).assign(G=list(G))
tree = pltree("G ~ x", data=d, minsize=1)
```

The vignette in [docs/overview.md](docs/overview.md) runs every example of the R Overview vignette. [docs/r-to-python.md](docs/r-to-python.md) lists each R function with its Python counterpart. [docs/compatibility.md](docs/compatibility.md) gives the status of each function against R: verified, deliberately different or not ported. Changes between releases are in [NEWS.md](NEWS.md).

## What is ported

| Area | Functions |
|---|---|
| Rankings | `as_rankings`, `rankings`, `group`, `aggregate`, `freq`, `rbind`, `as_grouped_rankings`, `as_aggregated_rankings`, `choices`, `complete`, `decode`, `adjacency`, `connectivity`, `is_na`, `na_omit` |
| PrefLib | `read_soc`, `read_soi`, `read_toc`, `read_toi` |
| Models | `PlackettLuce` with ties, weights, pseudo-rankings, normal priors, starting values, and fixed or estimated adherence (`adherence`, `gamma`) |
| Summaries | `coef`, `vcov`, `summary`, `itempar`, `logLik`, `deviance`, `AIC`, `qvcalc`, `fitted`, `simulate`, `estfun` |
| Item covariates | `pladmm`, a linear predictor for log-worth fitted by ADMM, with `coef`, `vcov`, `summary`, `itempar`, `predict`, `fitted`, `estfun`, `anova`, `logLik`, `AIC` |
| Trees | `pltree`, with or without a `worth` formula, with instability tests on all parameters or on those named in `parm`, `plfit`, `predict`, `coef`, `itempar`, `vcov`, `AIC` on new data, `fitted`, `nodeids`, `plot` |
| Data | `beans`, `nascar`, `pudding`, `salad`, and the PrefLib example files |

Not ported yet: normal priors inside trees and the ordinal tests of `mob_control(ordinal = )` other than the default. They raise `NotImplementedError`.

## How it differs from R

- `pladmm` and trees with a `worth` formula run the same ADMM steps as R and give the same estimates and iteration counts, many times faster. Worth formulas take main effects of columns, as `~ acetic + gluconic`, with treatment or sum contrasts.
- `method` works as in R. Iterative scaling, the default, follows R step by step from R's starting values, with Steffensen acceleration, so estimates match R, also when `maxit` stops it early, and so do iteration counts unless rounding decides the last step. BFGS and L-BFGS use scipy instead of optim and lbfgs and reach the same optimum. With a normal prior the default switches to BFGS, as in R.
- With a gamma prior on adherence, Python reaches the posterior mode more closely than R, whose `optim()` steps stop early. `fitted()` uses the model's tie probabilities with adherence, where R does not (see [docs/compatibility.md](docs/compatibility.md)).
- Random draws (`simulate`) use NumPy, so they differ from R for the same seed.
- Plots use matplotlib instead of base R graphics.

## Validation

`tests/` holds a Python file for each file of `tests/testthat` in the R package, plus the Overview vignette and the README. The expected values come from R (`tests/fixtures/make_fixtures.R`). Coefficients, standard errors, quasi-variances, log-likelihoods, residual degrees of freedom and trees agree with R, mostly to six decimals or better.

```bash
pip install -e ".[test]"
pytest
```

## Licence

GPL-3, as the R package PlackettLuce from which this code derives.


