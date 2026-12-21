# Compatibility with R PlackettLuce

pyPlackettLuce is a native Python port. It needs no R at run time. R is used only to generate the reference values in `tests/fixtures/` with `tests/fixtures/make_fixtures.R`.

## Reference

| | Version | Source |
|---|---|---|
| PlackettLuce | 0.4.5 (CRAN) | hturner/PlackettLuce `master` at 411b1ef, which has no 0.4.5 tag |
| partykit | 1.2.29 | CRAN |
| psychotree | 0.16.3 | CRAN, for the Bradley-Terry tree comparisons |
| qvcalc | 1.0.4 | CRAN |
| R | 4.5.3 | conda-forge |

## Status of each R export

**Verified** means a test compares the Python result with R values in the fixtures, or with a value derived from them, at the tolerance given. **Python only** marks additions with no R counterpart.

| R | Python | Status | Notes |
|---|---|---|---|
| `as.rankings()`, `rankings()` | `as_rankings()`, `rankings()` | Verified, exact | dense, orderings, top-n, long input, ties, partial rankings |
| `group()`, `as.grouped_rankings()` | `group()`, `as_grouped_rankings()` | Verified, exact | `grouped_rankings()` is deprecated in R; use `group()` |
| `aggregate()`, `freq()`, `as.aggregated_rankings()` | same | Verified, exact | |
| `rbind()` | `rbind()` | Verified, exact | items aligned by name |
| `adjacency()`, `connectivity()` | same | Verified, exact | connected, weakly connected and disconnected networks |
| `choices()`, `complete()`, `decode()` | same | Verified, exact | `decode()` takes a dict or named Series for the named vector of R |
| `read.soc()`, `read.soi()`, `read.toc()`, `read.toi()` | `read_soc()` and so on | Verified, exact | |
| `PlackettLuce()` | `PlackettLuce()` | Verified, 1e-12 for iterative scaling | see Algorithms |
| `coef()`, `logLik()`, `deviance()`, `AIC()`, `vcov()`, `summary()` | same | Verified, 1e-6 or tighter | `vcov()` with and without normal priors |
| `itempar()` | `itempar()` | Verified, 1e-6 | `ref`, `alias`, `log`, `vcov` |
| `qvcalc()` | `qvcalc()` | Verified, 1e-6 | quasi-variances and worst errors |
| `fitted()`, `estfun()` | same | Verified, 1e-6 | |
| `simulate()` | `simulate()` | Distributional check | NumPy draws, so not the same stream as R for one seed; a test recovers the parameters on average |
| `pladmm()` and methods | `pladmm()` | Verified, 1e-10 | same steps, estimates and iteration counts as R |
| `pltree()`, `plfit()` | `pltree()`, `plfit()` | Verified, splits exact, coefficients 1e-6 | score tests, `minsize`, `maxdepth`, `alpha`, binary and ordered splits |
| `pltree(parm = )` | `pltree(parm=)` | Verified, test statistics and p-values 1e-5, splits exact | beans tree, by name with `ref` and by position; a name with no estimating function, such as the reference, is refused |
| `pltree(worth = )` | `pltree(worth=)` | Verified, 1e-10 | including the Topmodel2007 tree |
| `PlackettLuce(adherence = )` | `PlackettLuce(adherence=)` | Verified, 1e-12 | fixed adherence per ranker, also for grouped rankings and with weights; `estfun()` 1e-12 |
| `PlackettLuce(gamma = )` | `PlackettLuce(gamma=)` | Verified, see Adherence | estimated adherence with a gamma prior, alone or with a normal prior |
| `vcov()` with adherence | `vcov(type=)` | Verified, 1e-12 at R's estimates | expected and observed information, any `ref` |
| `pltree(gamma = )` | `pltree(gamma=)` | Verified, splits exact, coefficients 1e-3 | beans tree; fixed adherence is refused, as in R |
| `predict()`, `AIC(newdata)` of trees | same | Verified | node, itempar, rank, best |
| | `nobs()`, `BIC()` | Python only | R has no `nobs()` method for PlackettLuce, so `BIC()` fails there |

## Algorithms

`method` works as in R.

- **Iterative scaling** (the default) follows R step by step from R's starting values (PageRank worths, tie parameters at 0.1), with Steffensen acceleration and the same stopping rule. Estimates after a given number of iterations agree to 1e-12, so a fit stopped by `maxit` equals R's. Iteration counts to convergence match on the fruits and nascar data. When the stopping statistic sits close to `epsilon` in the last Steffensen steps, rounding decides the iteration at which it falls below, and the count can differ by one or two from R and between machines. Fitting the pudding data to convergence takes 11 iterations in R and 9 or 10 in Python, with estimates 2e-10 apart.
- **BFGS** and **L-BFGS** use scipy instead of `optim()` and lbfgs. They reach the same optimum, within the optimiser tolerance, but the iteration counts and the last digits differ from R. `control` passes options to scipy.
- With a normal prior the default switches to BFGS, and asking for iterative scaling is an error, as in R.

## Adherence

With fixed adherence the fit follows R exactly, including iterative scaling.

With a gamma prior, R alternates an `optim()` fit of the worths for fixed adherence with an `optim()` fit of the log-adherence for fixed worths. Python alternates the same two fits with scipy and the same stopping rule. R's `optim()` stops early in both steps, so its estimates sit up to 2.4e-3 from the posterior mode in the test examples, and one of them (weighted rankings) reports no convergence after 10 rounds. Python lands within 1e-4 of the mode, checked by maximising the log-posterior jointly over all parameters. The tests therefore compare Python with R at 5e-3 and with the joint mode at 1e-4. `vcov()` is checked at R's own estimates, where it equals R to 1e-12.

`fitted()` differs from R on purpose for tied choices with adherence. R raises the product of the worths in a tie to the power of adherence and then divides by the tie size, which is (prod alpha)^a / k. The model uses (prod alpha)^(a/k), so Python's fitted probabilities reproduce the log-likelihood of the fit and R's do not. With adherence, `fitted()` returns one row per choice, as R does.

## Not supported

| R | Behaviour in Python |
|---|---|
| Normal priors inside `pltree()` | `NotImplementedError` |
| `mob_control(ordinal = )` other than the default chi-squared test | `NotImplementedError` |
| `str()` | use `print()` or `repr()` |

## Tolerances

Exact for rankings, labels and tree partitions. 1e-12 for iterative scaling estimates and log-likelihoods. 1e-10 for PLADMM. 1e-6 for standard errors, quasi-variances and tree coefficients, set by the convergence tolerance of R. Comparisons with R's own `expect_equal()` tolerance of 1e-4 are kept where the R tests use it, for example PLADMM against `PlackettLuce()`.
