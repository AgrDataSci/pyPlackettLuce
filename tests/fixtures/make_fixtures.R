# Reference values from the R package PlackettLuce for the Python tests.
#
# Each block reproduces a scenario of the R test suite (tests/testthat) or of
# the Overview vignette and stores the values its assertions check. The
# Python tests in tests/ compare pyplackettluce against these values.
#
# Run from the repository root with R and the packages PlackettLuce,
# psychotree, BradleyTerry2 and jsonlite installed:
#   Rscript tests/fixtures/make_fixtures.R

library(PlackettLuce)
library(psychotree)
library(BradleyTerry2)
library(jsonlite)
library(sandwich)

out = list()
num = function(x) unname(as.vector(x))
mat = function(x) unname(as.matrix(x))
model_values = function(m, ref = 1L) {
  list(coef = num(coef(m, ref = ref)),
       coef_names = names(coef(m)),
       coef_raw = num(coef(m, log = FALSE)),
       loglik = as.numeric(logLik(m)),
       df = attr(logLik(m), "df"),
       null_loglik = m$null.loglik,
       df_residual = m$df.residual,
       df_null = m$df.null,
       rank = m$rank,
       aic = AIC(m),
       deviance = deviance(m),
       vcov = mat(vcov(m, ref = ref)),
       se = num(summary(m, ref = ref)$coefficients[, 2]))
}

# fruits: artificial example in ?PlackettLuce -------------------------------
R = matrix(c(1, 2, 0, 0,
             4, 1, 2, 3,
             2, 1, 1, 1,
             1, 2, 3, 0,
             2, 1, 1, 0,
             1, 0, 3, 2), nrow = 6, byrow = TRUE)
colnames(R) = c("apple", "banana", "orange", "pear")
m = PlackettLuce(R)
m0 = PlackettLuce(R, npseudo = 0)
out$fruits = model_values(m)
out$fruits$coef_ref2 = num(coef(m, ref = 2))
out$fruits$coef_refnull = num(coef(m, ref = NULL))
out$fruits$itempar = num(itempar(m))
out$fruits$itempar_vcov = mat(attr(itempar(m), "vcov"))
out$fruits$itempar_log = num(itempar(m, log = TRUE, ref = 2))
out$fruits$itempar_log_vcov = mat(attr(itempar(m, log = TRUE, ref = 2), "vcov"))
out$fruits_mle = model_values(m0)
out$fruits_mle$estfun = mat(estfun(m0, ref = NULL))
out$fruits_mle$fitted = num(fitted(m0, aggregate = FALSE)$fitted)
f = fitted(m0)
out$fruits_mle$fitted_agg = num(f$fitted)
out$fruits_mle$fitted_agg_n = num(f$n)
out$fruits_mle$qvcalc = mat(qvcalc(m0)$qvframe)
out$fruits_mle$relerrs = num(qvcalc(m0)$relerrs)
out$fruits_mle$worst = num(qvcalc:::worstErrors(qvcalc(m0)))

# fruits with three items: snapshots of test-S3-methods ----------------------
R3 = matrix(c(1, 2, 0,
              3, 1, 2,
              2, 1, 1,
              1, 2, 3,
              2, 1, 1,
              1, 0, 2), nrow = 6, byrow = TRUE)
colnames(R3) = c("apple", "banana", "orange")
m3 = PlackettLuce(rankings = R3)
out$fruits3 = model_values(m3)
f = fitted(m3)
out$fruits3$fitted = num(f$fitted)
out$fruits3$fitted_n = num(f$n)
f2 = fitted(m3, aggregate = FALSE)
out$fruits3$fitted_noagg = num(f2$fitted)
f3 = fitted(m3, free = FALSE)
out$fruits3$fitted_notfree = num(f3$fitted)
m3w = PlackettLuce(rankings = R3[-5, ], weights = c(1, 1, 2, 1, 1))
out$fruits3_weighted = model_values(m3w)

# ties: test-ties ------------------------------------------------------------
Rt = matrix(c(1, 2, 0, 0,
              4, 1, 2, 3,
              2, 1, 1, 1,
              1, 2, 3, 0,
              2, 1, 3, 0,
              1, 0, 3, 2,
              1, 1, 1, 1), nrow = 7, byrow = TRUE)
colnames(Rt) = c("apple", "banana", "orange", "pear")
R2t = Rt
R2t[3, ] = c(2, 1, 1, 0)
out$ties_R = model_values(PlackettLuce(as.rankings(Rt), npseudo = 0))
mt = PlackettLuce(as.rankings(R2t), npseudo = 0)
out$ties_R2 = model_values(mt)
out$ties_R2$fitted = num(fitted(mt, aggregate = FALSE)$fitted)
out$ties_R2$estfun_colsums = num(colSums(estfun(mt, ref = NULL)))

# paired comparisons and partial rankings: test-log-likelihood ---------------
M = matrix(c(1, 2,
             3, 1,
             1, 4,
             2, 1,
             2, 3,
             4, 3), nrow = 6, byrow = TRUE)
out$pairs = model_values(PlackettLuce(as.rankings(M, "ordering"), npseudo = 0))
M2 = matrix(c(1, 2, 0, 0,
              3, 1, 4, 0,
              1, 4, 0, 0,
              2, 1, 4, 3,
              2, 3, 4, 0,
              1, 2, 3, 0), nrow = 6, byrow = TRUE)
out$partial = model_values(PlackettLuce(as.rankings(M2, "ordering"), npseudo = 0))

# icehockey (BradleyTerry2) -------------------------------------------------
icehockey2 = subset(icehockey, result != 0.5)
Ri = matrix(0, nrow = nrow(icehockey2), ncol = nlevels(icehockey2$visitor))
Ri[cbind(seq_len(nrow(icehockey2)), icehockey2$visitor)] = 2 - icehockey2$result
Ri[cbind(seq_len(nrow(icehockey2)), icehockey2$opponent)] = icehockey2$result + 1
write.csv(Ri, "tests/fixtures/icehockey_rankings.csv", row.names = FALSE)
mi = PlackettLuce(Ri, npseudo = 0)
out$icehockey = list(coef = num(coef(mi)), loglik = as.numeric(logLik(mi)),
                     df = attr(logLik(mi), "df"))

# pseudo-rankings: test-pseudo -----------------------------------------------
X = matrix(c(1, 2, 0, 0,
             2, 1, 3, 0,
             0, 0, 1, 2,
             0, 0, 2, 1), ncol = 4, byrow = TRUE)
X = as.rankings(X)
out$pseudo1 = model_values(PlackettLuce(X, npseudo = 1))
G = group(X, c(1, 1, 2, 2))
out$pseudo1_grouped = model_values(PlackettLuce(G, npseudo = 1))
m5 = PlackettLuce(G, npseudo = 0.5)
out$pseudo05_grouped = model_values(m5)
out$pseudo05_grouped$estfun_colsums = num(colSums(estfun(m5)))

# normal prior: test-agrank and test-vcov -----------------------------------
Rtri = matrix(c(1, 2, 3, 0,
                0, 1, 2, 3,
                2, 1, 0, 3,
                1, 2, 3, 0,
                2, 0, 1, 3,
                1, 0, 3, 2), nrow = 6, byrow = TRUE)
colnames(Rtri) = c("apple", "banana", "orange", "pear")
out$triples_mle = model_values(PlackettLuce(rankings = Rtri, npseudo = 0))
prior = list(mu = c(-0.05, -0.05, -2, -3),
             Sigma = matrix(c(1, 0.5, 0.1, -0.5,
                              0.5, 1.1, 0.1, 0.1,
                              0.1, 0.1, 1.2, 0.2,
                              -0.5, 0.1, 0.2, 1.3), 4, 4, byrow = TRUE))
mp = PlackettLuce(rankings = Rtri, npseudo = 0, normal = prior, start = exp(prior$mu))
out$triples_normal = model_values(mp)
out$triples_normal$logposterior = mp$logposterior
mp2 = PlackettLuce(rankings = as.rankings(R), npseudo = 0, normal = prior)
out$fruits_normal = model_values(mp2)
out$fruits_normal$logposterior = mp2$logposterior
mp3 = PlackettLuce(rankings = as.rankings(R), npseudo = 0, normal = prior,
                   weights = rep(50, nrow(R)))
out$fruits_normal_w50 = model_values(mp3)

# pudding: test-vcov, test-weights and the Overview vignette ----------------
i_wins = data.frame(Winner = pudding$i, Loser = pudding$j)
j_wins = data.frame(Winner = pudding$j, Loser = pudding$i)
ties = data.frame(Winner = asplit(pudding[c("i", "j")], 1), Loser = rep(NA, 15))
Rp = as.rankings(rbind(i_wins, j_wins, ties), input = "orderings")
w = unlist(pudding[c("w_ij", "w_ji", "t_ij")])
mpud = PlackettLuce(Rp, npseudo = 0, weights = w)
out$pudding = model_values(mpud)
out$pudding$vcov_ref2 = mat(vcov(mpud, ref = 2))
out$pudding$vcov_ref23 = mat(vcov(mpud, ref = 2:3))
out$pudding$vcov_refnull = mat(vcov(mpud, ref = NULL))
out$pudding$qvframe = mat(qvcalc(mpud)$qvframe)
mpud7 = suppressWarnings(PlackettLuce(Rp, npseudo = 0, weights = w, maxit = 7))
out$pudding_maxit7 = list(coef_raw = num(coef(mpud7, log = FALSE)))

# netflix: README -------------------------------------------------------------
netflix = read.soc(system.file("extdata", "netflix.soc", package = "PlackettLuce"))
Rn = as.rankings(netflix[, -1], input = "orderings", items = attr(netflix, "items"))
mn = PlackettLuce(Rn, weights = netflix$Freq)
out$netflix = model_values(mn)
out$netflix$qvframe = mat(qvcalc(mn)$qvframe)
mn0 = PlackettLuce(Rn, weights = netflix$Freq, npseudo = 0)
out$netflix_mle = model_values(mn0)

# toy network: Overview vignette ---------------------------------------------
Rtoy = matrix(c(1, 2, 0, 0,
                2, 0, 1, 0,
                1, 0, 0, 2,
                2, 1, 0, 0,
                0, 1, 2, 0), byrow = TRUE, ncol = 4,
              dimnames = list(NULL, LETTERS[1:4]))
Rtoy = as.rankings(Rtoy)
out$toy = list(adjacency = mat(adjacency(Rtoy)),
               membership = num(connectivity(adjacency(Rtoy))$membership),
               no = connectivity(adjacency(Rtoy))$no)
out$toy_abc = model_values(PlackettLuce(Rtoy[, -4], npseudo = 0))
out$toy_abcd = model_values(PlackettLuce(Rtoy))

# nascar: Overview vignette ----------------------------------------------------
Rnas = as.rankings(nascar, input = "orderings", items = attr(nascar, "drivers"))
mnas83 = PlackettLuce(Rnas[, seq_len(83)], npseudo = 0)
mnas = PlackettLuce(Rnas)
out$nascar83 = list(coef = num(coef(mnas83)), loglik = as.numeric(logLik(mnas83)),
                    names = names(coef(mnas83)))
out$nascar = list(coef = num(coef(mnas)), loglik = as.numeric(logLik(mnas)),
                  se = num(summary(mnas)$coefficients[, 2]), names = names(coef(mnas)))

# Topmodel2007: test-pltree, test-weights, test-start -------------------------
data("Topmodel2007", package = "psychotree")
pc = as.matrix(Topmodel2007$preference)
write.csv(cbind(as.data.frame(pc), Topmodel2007[, -1]),
          "tests/fixtures/topmodel2007.csv", row.names = FALSE)
Gt = as.grouped_rankings(Topmodel2007$preference)
plmod = plfit(Gt, npseudo = 0, ref = "Anja", estfun = TRUE, object = TRUE)
out$topmodel_plfit = list(coef = num(plmod$coefficients),
                          estfun = mat(plmod$estfun),
                          objfun = plmod$objfun)
wt = rep.int(1, nrow(Topmodel2007))
wt[1:5] = 2
m4 = PlackettLuce(Gt, weights = wt, npseudo = 0)
out$topmodel_weighted = model_values(m4)
bt = bttree(preference ~ ., data = Topmodel2007, minsize = 5, ref = "Anja")
pl = pltree(Gt ~ ., npseudo = 0, data = Topmodel2007[, -1], minsize = 5, ref = "Anja")
out$topmodel_tree = list(
  nodeids = nodeids(pl, terminal = TRUE),
  itempar = mat(itempar(pl)),
  itempar_bt = mat(itempar(bt)),
  coef = mat(coef(pl)),
  node = as.numeric(predict(pl, type = "node")),
  node_new = as.numeric(predict(pl, newdata = Topmodel2007[1:3, ], type = "node")),
  pred_itempar_new = mat(predict(pl, newdata = Topmodel2007[1:3, ], type = "itempar")),
  pred_rank_new = mat(predict(pl, newdata = Topmodel2007[1:3, ], type = "rank")),
  pred_best = as.character(predict(pl, type = "best")),
  aic = AIC(pl),
  loglik = as.numeric(logLik(pl)),
  df = attr(logLik(pl), "df"),
  pvalues = sapply(nodeids(pl), function(i) {
    p = partykit::info_node(pl[[i]]$node)$p.value
    if (is.null(p)) NA else p
  }))
tw = pltree(Gt ~ ., data = Topmodel2007[, -1], minsize = 5, weights = wt,
            alpha = 0, npseudo = 0)
out$topmodel_tree_weighted = list(coef = num(coef(tw)), loglik = as.numeric(logLik(tw)))

# beans trees: test-pltree and the Overview vignette --------------------------
example("beans", package = "PlackettLuce", echo = FALSE)
n = nrow(beans)
Gb = group(R, index = rep(seq_len(n), 4))
weights = c(rep(0.3, 177), rep(2, 481), rep(0.3, 184))
tb = pltree(Gb ~ season, data = beans, alpha = 0.05, weights = weights)
out$beans_weighted_tree = list(
  nodeids = nodeids(tb, terminal = TRUE),
  itempar = mat(itempar(tb)),
  aic = AIC(tb),
  loglik = as.numeric(logLik(tb)),
  coef = mat(coef(tb)))
mb1 = PlackettLuce(Gb, weights = weights)
out$beans_grouped_weighted = model_values(mb1)
tb1 = pltree(Gb ~ maxTN, data = beans, alpha = 0)
out$beans_single_node = list(itempar = num(itempar(tb1)), aic = AIC(tb1))
beans$year = factor(beans$year)
tv = pltree(Gb ~ ., data = beans[c("season", "year", "maxTN")],
            minsize = 0.05 * n, maxdepth = 3)
out$beans_vignette_tree = list(
  nodeids = nodeids(tv, terminal = TRUE),
  coef = mat(coef(tv)),
  loglik = as.numeric(logLik(tv)),
  aic = AIC(tv),
  node = as.numeric(predict(tv, type = "node")))

# PrefLib files: test-preflib ------------------------------------------------
pref = function(reader, file) {
  x = reader(system.file("extdata", file, package = "PlackettLuce"))
  a = as.aggregated_rankings(x)
  list(freq = num(a$freq), rankings = mat(unclass(a$ranking)),
       items = colnames(unclass(a$ranking)))
}
out$preflib = list(netflix = pref(read.soc, "netflix.soc"),
                   cities = pref(read.soi, "cities.soi"),
                   skaters = pref(read.toc, "skaters.toc"),
                   qualities = pref(read.toi, "education_qualities.toi"))

writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, na = "null", pretty = TRUE),
           "tests/fixtures/r_reference.json")
cat("PlackettLuce", as.character(packageVersion("PlackettLuce")), "\n")
