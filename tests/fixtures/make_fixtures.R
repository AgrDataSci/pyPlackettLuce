# Reference values from the R package PlackettLuce for the Python tests.
#
# Each block reproduces a scenario of the R test suite (tests/testthat) or of
# the Overview vignette and stores the values its assertions check. The
# Python tests in tests/ compare pyplackettluce against these values.
#
# Run from the repository root with R and the packages PlackettLuce,
# psychotree, BradleyTerry2, survival and jsonlite installed:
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


# PLADMM: test-admm, test-S3-methods-PLADMM, test-estfun-PLADMM,
# test-itempar-PLADMM, test-predict-PLADMM, test-pltree-PLADMM -----------
library(survival)
salad_rankings = as.rankings(salad)
features = data.frame(salad = LETTERS[1:4],
                      acetic = c(0.5, 0.5, 1, 0),
                      gluconic = c(0, 10, 0, 10))
salad_long_rankings = data.frame(features[t(col(salad)), ],
                                 ranking = c(t(salad)),
                                 chid = c(t(row(salad))))
salad_pairs = as.matrix(salad)
salad_pairs[salad_pairs %in% c(3, 4)] = 0
salad_pairs = as.rankings(salad_pairs)
ip = function(x) list(value = num(x), vcov = if (!is.null(attr(x, "vcov"))) mat(attr(x, "vcov")),
                      names = names(x))
pladmm_values = function(m) {
  list(coef = num(coef(m)), coef_names = names(coef(m)), pi = num(m$pi),
       tilde_pi = num(m$tilde_pi), u = num(m$u), loglik = num(m$loglik),
       iter = m$iter, conv = m$conv, rank = m$rank, df_residual = m$df.residual,
       deviance = deviance(m), aic = AIC(m), vcov = mat(vcov(m)),
       estfun = mat(estfun(m)), fitted = num(fitted(m)),
       se = num(summary(m)$coefficients[, 2]))
}
anova_values = function(a) lapply(as.list(a), num)

M = matrix(c(1, 2, 0, 0,
             3, 1, 4, 0,
             1, 4, 0, 0,
             2, 1, 4, 3,
             2, 3, 4, 0,
             1, 2, 3, 0), nrow = 6, byrow = TRUE)
Rf = as.rankings(M, "ordering")
colnames(Rf) = c("apple", "banana", "orange", "pear")
dat = data.frame(fruit = factor(colnames(Rf), levels = colnames(Rf)))
m_fruit = pladmm(Rf, ~ fruit, dat, rho = 1, rtol = 1e-5)

m_salad0 = pladmm(salad_rankings, ~ salad, data = features, rho = 8)
m_salad0_tight = pladmm(salad_rankings, ~ salad, data = features, rho = 8, rtol = 1e-5)
m_salad = pladmm(salad_rankings, ~ acetic + gluconic, data = features, rho = 8)
m_salad_tight = pladmm(salad_rankings, ~ acetic + gluconic, data = features, rho = 8,
                       rtol = 1e-5)
ro = coxph(Surv(ranking, status) ~ acetic + gluconic + strata(chid),
           data = cbind(salad_long_rankings, status = 1))
agg = aggregate(salad_rankings)
m_agg = pladmm(agg$ranking, ~ salad, data = features, weights = agg$freq, rho = 8)

m_pairs0 = pladmm(salad_pairs, ~ salad, data = features, rho = 1, rtol = 1e-6)
m_pairs = pladmm(salad_pairs, ~ acetic + gluconic, data = features, rho = 2)
m_pairs_sum = pladmm(salad_pairs, ~ salad, data = features, rho = 1,
                     contrasts = list(salad = "contr.sum"), rtol = 1e-5)
winner = apply(salad_pairs == 1, 1, which)
loser = apply(salad_pairs == 2, 1, which)
lev = colnames(salad_pairs)
contests = data.frame(winner = factor(lev[winner], levels = lev),
                      loser = factor(lev[loser], levels = lev))
bt_pairs = suppressWarnings(BTm(outcome = rep(1, nrow(salad_pairs)), winner, loser,
                                ~ acetic[..] + gluconic[..],
                                data = list(contests = contests, predictors = features)))

out$pladmm = list(
  fruit = pladmm_values(m_fruit),
  salad0 = c(pladmm_values(m_salad0),
             list(anova = anova_values(anova(m_salad0)))),
  salad0_tight = c(pladmm_values(m_salad0_tight),
                   list(itempar = ip(itempar(m_salad0_tight)),
                        itempar_log = ip(itempar(m_salad0_tight, log = TRUE)),
                        itempar_ref1 = ip(itempar(m_salad0_tight, ref = 1)),
                        itempar_ref1_log = ip(itempar(m_salad0_tight, ref = 1, log = TRUE)),
                        itempar_ref12_log = ip(itempar(m_salad0_tight, ref = 1:2, log = TRUE)),
                        itempar_ref2_alias = ip(itempar(m_salad0_tight, ref = 2, alias = FALSE,
                                                        log = TRUE)),
                        predict_new = num(predict(m_salad0_tight, newdata = features[1:2, ])),
                        predict_itempar_new = num(predict(m_salad0_tight, type = "itempar",
                                                          newdata = features[1:2, ])))),
  salad = c(pladmm_values(m_salad),
            list(anova = anova_values(anova(m_salad)),
                 anova2 = anova_values(anova(m_salad0, m_salad)),
                 itempar = ip(itempar(m_salad)))),
  salad_tight = pladmm_values(m_salad_tight),
  coxph = list(coef = num(coef(ro)), loglik = as.numeric(logLik(ro)), vcov = mat(vcov(ro)),
               estfun = mat(rowsum(estfun(ro), salad_long_rankings$chid))),
  agg = c(pladmm_values(m_agg), list(anova = anova_values(anova(m_agg)),
                                     itempar = ip(itempar(m_agg)))),
  pairs0 = c(pladmm_values(m_pairs0),
             list(itempar = ip(itempar(m_pairs0)),
                  itempar_ref1_log = ip(itempar(m_pairs0, ref = 1, log = TRUE)))),
  pairs = c(pladmm_values(m_pairs),
            list(itempar_ref1_log = ip(itempar(m_pairs, ref = 1, log = TRUE)),
                 itempar = ip(itempar(m_pairs)),
                 predict_se = num(predict(m_pairs, se.fit = TRUE)$se.fit),
                 pred1 = lapply(predict(m_pairs, type = "itempar", ref = 2:3, se.fit = TRUE), num),
                 pred2 = lapply(predict(m_pairs, type = "itempar", newdata = features[2:3, ],
                                        se.fit = TRUE), num),
                 bt_ability = num(BTabilities(bt_pairs)[, "ability"]),
                 bt_se = num(BTabilities(bt_pairs)[, "s.e."]))),
  pairs_sum = c(pladmm_values(m_pairs_sum),
                list(predict = num(predict(m_pairs_sum)),
                     predict_se = num(predict(m_pairs_sum, se.fit = TRUE)$se.fit)))
)

# pltree with a worth formula
G = group(salad_rankings, rep(1:2, nrow(salad_rankings) / 2))
set.seed(2)
zvar = data.frame(z1 = rnorm(length(G)), z2 = rpois(length(G), lambda = 2))
t1 = pltree(G ~ ., worth = ~ acetic + gluconic, data = list(zvar, features), rho = 8)
w = c(0.2, 0.6)
t1w = pltree(G ~ ., worth = ~ acetic + gluconic, data = list(zvar, features),
             weights = w, rho = 1)
m1w = pladmm(salad, ~ acetic + gluconic, data = features,
             weights = rep(w, nrow(salad_rankings) / 2), rho = 1)

salad_rankings2 = as.rankings(salad[, -4])
G = group(salad_rankings2, rep(1:8, nrow(salad_rankings) / 8))
set.seed(1)
zvar2 = data.frame(z1 = rnorm(length(G)), z2 = rpois(length(G), lambda = 2))
t2 = pltree(G ~ ., worth = ~ acetic + gluconic, data = list(zvar2, features[1:3, ]),
            rho = 1, minsize = 4, alpha = 0.8)
salad_rankings_new = as.rankings(rbind(cbind(salad[2:3, -4], D = 0), salad[5:6, ]))
G_new = group(salad_rankings_new, c(1, 1, 2, 2))
zvar_new = rbind(zvar2[1, ], data.frame(z1 = 0, z2 = 1))
newdata = list(cbind(data.frame(G = G_new), zvar_new), features)
zvar2$G = G
old_node = predict(t2, type = "node")

out$pltree_worth = list(
  one_node = list(z1 = zvar$z1, z2 = zvar$z2, coef = num(coef(t1)),
                  itempar = num(itempar(t1)), vcov = mat(vcov(t1)[[1]]), aic = AIC(t1),
                  coef_pladmm = num(coef(m_salad)), aic_pladmm = AIC(m_salad)),
  weighted = list(coef = num(coef(t1w)), itempar = num(itempar(t1w)),
                  vcov = mat(vcov(t1w)[[1]]), aic = AIC(t1w), coef_pladmm = num(coef(m1w)),
                  aic_pladmm = AIC(m1w)),
  two_node = list(z1 = zvar2$z1, z2 = zvar2$z2, nodeids = nodeids(t2, terminal = TRUE),
                  coef = mat(coef(t2)), loglik = as.numeric(logLik(t2)),
                  df = attr(logLik(t2), "df"), aic = AIC(t2),
                  pvalue = info_node(node_party(t2))$p.value,
                  node = num(as.numeric(old_node)),
                  node_new = num(as.numeric(predict(t2, newdata = newdata, type = "node"))),
                  itempar_new = mat(predict(t2, newdata = newdata, type = "itempar")),
                  itempar_new_log = mat(predict(t2, newdata = newdata, type = "itempar",
                                                log = TRUE)),
                  rank_new = mat(predict(t2, newdata = newdata, type = "rank")),
                  best = as.character(predict(t2, type = "best")),
                  best_new = as.character(predict(t2, newdata = newdata, type = "best")),
                  aic_new = AIC(t2, newdata = list(zvar2, features[1:3, ])),
                  aic_node3 = AIC(t2, newdata = list(zvar2[old_node == "3", -1],
                                                     features[1:3, ])),
                  loglik_node3 = as.numeric(logLik(t2[[3]])))
)
data("Topmodel2007", package = "psychotree")
bt5 = bttree(preference ~ ., data = Topmodel2007, minsize = 5, ref = "Anja")
out$pltree_worth$topmodel_bt = list(itempar = mat(itempar(bt5)),
                                    node = as.numeric(predict(bt5, type = "node")))
G = as.grouped_rankings(Topmodel2007$preference)
models = colnames(attr(G, "rankings"))
models = factor(models, levels = models)
pl5 = pltree(G ~ ., worth = ~ models,
             data = list(Topmodel2007[, -1], data.frame(models = models)),
             minsize = 30, rho = 1)
newdata = list(Topmodel2007[1:3, -1], data.frame(models = models))
out$pltree_worth$topmodel_pl = list(
  itempar = mat(itempar(pl5)), coef = mat(coef(pl5)), loglik = as.numeric(logLik(pl5)),
  aic = AIC(pl5), itempar_log = mat(predict(pl5, type = "itempar", log = TRUE)),
  itempar_new = mat(predict(pl5, newdata = newdata, type = "itempar")),
  rank_new = mat(predict(pl5, newdata = newdata, type = "rank")),
  best = as.character(predict(pl5, type = "best")),
  best_new = as.character(predict(pl5, newdata = newdata, type = "best")),
  node_new = as.numeric(predict(pl5, newdata = newdata, type = "node")))


# iterative scaling: iterations, early stops and Steffensen acceleration ----
is_fit = function(m) list(coef = num(coef(m, log = FALSE)), iter = m$iter,
                          loglik = m$loglik, conv = m$conv)
data(pudding)
i_wins = data.frame(Winner = pudding$i, Loser = pudding$j)
j_wins = data.frame(Winner = pudding$j, Loser = pudding$i)
ties = data.frame(Winner = asplit(pudding[c("i", "j")], 1), Loser = rep(NA, 15))
R_pud = as.rankings(rbind(i_wins, j_wins, ties), input = "orderings")
w_pud = unlist(pudding[c("w_ij", "w_ji", "t_ij")])
R_nas = as.rankings(nascar, input = "orderings", items = attr(nascar, "drivers"))
R = matrix(c(1, 2, 0, 0, 4, 1, 2, 3, 2, 1, 1, 1, 1, 2, 3, 0, 2, 1, 1, 0, 1, 0, 3, 2),
           nrow = 6, byrow = TRUE)
colnames(R) = c("apple", "banana", "orange", "pear")
fruits_bfgs = PlackettLuce(R, method = "BFGS", control = list(reltol = 1e-10))
out$iterative_scaling = list(
  fruits = is_fit(PlackettLuce(R)),
  fruits_npseudo0 = is_fit(PlackettLuce(R, npseudo = 0)),
  fruits_maxit3 = is_fit(suppressWarnings(PlackettLuce(R, maxit = 3))),
  fruits_no_steffensen = is_fit(PlackettLuce(R, steffensen = 0)),
  pudding_maxit7 = c(is_fit(suppressWarnings(PlackettLuce(R_pud, weights = w_pud,
                                                          npseudo = 0, maxit = 7))),
                     list(se = num(summary(suppressWarnings(
                       PlackettLuce(R_pud, weights = w_pud, npseudo = 0,
                                    maxit = 7)))$coefficients[, 2]))),
  pudding = is_fit(PlackettLuce(R_pud, weights = w_pud, npseudo = 0)),
  nascar = is_fit(PlackettLuce(R_nas)),
  fruits_bfgs = list(coef = num(coef(fruits_bfgs, log = FALSE)),
                     loglik = fruits_bfgs$loglik)
)


# adherence: test-adherence, test-ties, test-estfun, test-vcov, test-pltree -
adh_fit = function(m) list(coef = num(coef(m, log = FALSE)), loglik = m$loglik,
                           null_loglik = m$null.loglik, logposterior = m$logposterior,
                           adherence = if (!is.null(m$adherence)) num(m$adherence),
                           ranker = if (!is.null(m$ranker)) num(m$ranker),
                           iter = m$iter, conv = m$conv, df_residual = m$df.residual,
                           rank = m$rank)
Rt = as.rankings(matrix(c(1, 2, 3, 0, 0, 1, 2, 3, 2, 1, 0, 3, 1, 2, 3, 0, 2, 0, 1, 3,
                          1, 0, 3, 2, 1, 2, 0, 0, 0, 1, 2, 0), nrow = 8, byrow = TRUE,
                        dimnames = list(NULL, c("apple", "banana", "orange", "pear"))))
Rf = as.rankings(matrix(c(1, 2, 0, 0, 4, 1, 2, 3, 2, 1, 1, 1, 1, 2, 3, 0, 2, 1, 1, 0,
                          1, 0, 3, 2), nrow = 6, byrow = TRUE,
                        dimnames = list(NULL, c("apple", "banana", "orange", "pear"))))
adh8 = seq(0.75, 1.25, length.out = 8)
alpha8 = seq(0.25, 0.75, length.out = 4)
mu8 = log(alpha8)
sigma8 = diag(1000000, 4)
fixed0 = PlackettLuce(rankings = Rt, npseudo = 0, maxit = 0, adherence = adh8, start = alpha8,
                      normal = list(mu = mu8, Sigma = sigma8))
fixed1 = PlackettLuce(rankings = Rt, npseudo = 0, adherence = adh8, start = alpha8,
                      normal = list(mu = mu8, Sigma = sigma8))
g10 = PlackettLuce(rankings = Rt, npseudo = 0, gamma = list(shape = 10, rate = 10))
g10G = PlackettLuce(group(Rt, seq(nrow(Rt))), npseudo = 0, gamma = list(shape = 10, rate = 10))
g100p = PlackettLuce(rankings = Rt, gamma = list(shape = 100, rate = 100))
gTRUE = PlackettLuce(rankings = Rt, gamma = TRUE)
w6 = c(3, 2, 5, 4, 3, 7)
gw = suppressWarnings(PlackettLuce(Rf, npseudo = 0, method = "BFGS", weights = w6,
                                   gamma = list(shape = 10, rate = 10)))
gwG = suppressWarnings(PlackettLuce(group(Rf[rep(seq(6), w6), ], index = rep(seq(6), w6)),
                                    npseudo = 0, method = "BFGS",
                                    gamma = list(shape = 10, rate = 10)))
R2t = as.rankings(matrix(c(1, 2, 0, 0, 4, 1, 2, 3, 2, 1, 1, 0, 1, 2, 3, 0, 2, 1, 3, 0,
                           1, 0, 3, 2, 1, 1, 1, 1), nrow = 7, byrow = TRUE,
                         dimnames = list(NULL, c("apple", "banana", "orange", "pear"))))
gties = PlackettLuce(rankings = R2t, npseudo = 0, gamma = list(shape = 100, rate = 100))
adh6 = seq(0.75, 1.25, length.out = 6)
est_fixed = PlackettLuce(rankings = Rf, npseudo = 0, adherence = adh6,
                         start = c(alpha8, seq(0.5, 1.5, length.out = 2)))
est_fixed_w = PlackettLuce(rankings = Rf, npseudo = 0, weights = c(2, 7, 3, 4, 10, 5),
                           adherence = adh6, start = c(alpha8, seq(0.5, 1.5, length.out = 2)))
vc_fixed = PlackettLuce(rankings = Rf, npseudo = 0, method = "BFGS", adherence = adh6)
vc_g = PlackettLuce(rankings = Rf, npseudo = 0, method = "BFGS",
                    gamma = list(shape = 100, rate = 100))
vc_g50 = PlackettLuce(rankings = Rf, npseudo = 0, method = "BFGS", weights = rep(50, 6),
                      gamma = list(shape = 100, rate = 100))
prior4 = list(mu = c(-0.05, -0.05, -2, -3),
              Sigma = matrix(c(1, 0.5, 0.1, -0.5, 0.5, 1.1, 0.1, 0.1, 0.1, 0.1, 1.2, 0.2,
                               -0.5, 0.1, 0.2, 1.3), 4, 4, byrow = TRUE))
Gv = group(Rf, index = c(1, 2, 3, 3, 4, 4))
vc_both = PlackettLuce(rankings = Gv, npseudo = 0, method = "BFGS", normal = prior4,
                       gamma = list(shape = 100, rate = 100))
vc_gG = PlackettLuce(rankings = Gv, npseudo = 0, method = "BFGS",
                     gamma = list(shape = 100, rate = 100))
vcs = function(m) list(expected = mat(vcov(m)), observed = mat(vcov(m, type = "observed")),
                       expected_ref2 = mat(vcov(m, ref = 2)),
                       expected_refnull = mat(vcov(m, ref = NULL)))
out$adherence = list(
  fixed0 = adh_fit(fixed0), fixed1 = adh_fit(fixed1),
  g10 = c(adh_fit(g10), list(vcov = vcs(g10), se = num(summary(g10)$coefficients[, 2]))),
  g10G = adh_fit(g10G), g100p = c(adh_fit(g100p), list(vcov = vcs(g100p))),
  gTRUE = adh_fit(gTRUE), gw = adh_fit(gw), gwG = adh_fit(gwG),
  gties = c(adh_fit(gties), list(vcov = vcs(gties))),
  est_fixed = c(adh_fit(est_fixed), list(estfun = mat(estfun(est_fixed, ref = NULL)),
                                         estfun_ref1 = mat(estfun(est_fixed)))),
  est_fixed_w = c(adh_fit(est_fixed_w), list(estfun = mat(estfun(est_fixed_w, ref = NULL)))),
  vc_fixed = c(adh_fit(vc_fixed), list(vcov = vcs(vc_fixed))),
  vc_g = c(adh_fit(vc_g), list(vcov = vcs(vc_g))),
  vc_g50 = c(adh_fit(vc_g50), list(vcov = vcs(vc_g50))),
  vc_both = c(adh_fit(vc_both), list(vcov = vcs(vc_both))),
  vc_gG = c(adh_fit(vc_gG), list(vcov = vcs(vc_gG)))
)
# beans: fixed adherence for grouped and ungrouped rankings, and a tree
bb = beans
bb$middle = complete(bb[c("best", "worst")], items = c("A", "B", "C"))
o3 = decode(bb[c("best", "middle", "worst")],
            items = bb[c("variety_a", "variety_b", "variety_c")], code = c("A", "B", "C"))
oc = unlist(bb[c("var_a", "var_b", "var_c")])
tv = unlist(bb[c("variety_a", "variety_b", "variety_c")])
o2 = data.frame(Winner = ifelse(oc == "Worse", "Local", tv),
                Loser = ifelse(oc == "Worse", tv, "Local"), stringsAsFactors = FALSE,
                row.names = NULL)
Rb = rbind(as.rankings(o3, input = "ordering"), as.rankings(o2, input = "ordering"))
Gbe = group(Rb, rep(seq_len(nrow(bb)), 4))
ra = seq(0.75, 1.25, length.out = nrow(bb))
b_fixed = PlackettLuce(Gbe, adherence = ra)
bb$G = Gbe
tree_g = pltree(G ~ season, data = bb, alpha = 0.05, gamma = list(shape = 10, rate = 10))
out$adherence$beans_fixed = adh_fit(b_fixed)
out$adherence$beans_tree = list(coef = mat(coef(tree_g, log = TRUE)),
                                nodeids = nodeids(tree_g, terminal = TRUE),
                                loglik = as.numeric(logLik(tree_g)),
                                objfun = -as.numeric(logLik(tree_g)),
                                node = as.numeric(predict(tree_g, type = "node")))

# pltree with parm: instability tests on chosen parameters --------------------
# parm selects columns of the decorrelated estimating functions, by name
# (items without the reference) or by position
example("beans", package = "PlackettLuce", echo = FALSE)
Gb = group(R, index = rep(seq_len(nrow(beans)), 4))
parm_tree = function(tr) {
  tst = partykit::info_node(tr[[1]]$node)$test
  list(statistic = num(tst["statistic", ]), p_value = num(tst["p.value", ]),
       nodeids = nodeids(tr, terminal = TRUE), itempar = mat(itempar(tr)),
       loglik = as.numeric(logLik(tr)))
}
tp_name = pltree(Gb ~ season + year + maxTN, data = beans, alpha = 0.05,
                 parm = c("PM2 Don Rey", "SJC 730-79"), ref = "Local")
tp_pos = pltree(Gb ~ season + year + maxTN, data = beans, alpha = 0.05, parm = 9:10)
tp_all = pltree(Gb ~ season + year + maxTN, data = beans, alpha = 0.05, ref = "Local")
out$pltree_parm = list(by_name = parm_tree(tp_name), by_position = parm_tree(tp_pos),
                       all = parm_tree(tp_all))

writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, na = "null", pretty = TRUE),
           "tests/fixtures/r_reference.json")
cat("PlackettLuce", as.character(packageVersion("PlackettLuce")), "\n")
