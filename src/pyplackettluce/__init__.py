"""pyPlackettLuce: Plackett-Luce models for rankings in Python.

A Python port of the R package PlackettLuce by Heather Turner, Ioannis
Kosmidis, David Firth and Jacob van Etten.
"""
from .rankings import (Rankings, AggregatedRankings, GroupedRankings, rankings,
                       as_rankings, as_aggregated_rankings, as_grouped_rankings,
                       aggregate, group, freq, rbind, is_na, na_omit)
from .network import adjacency, connectivity, choices, complete, decode, Adjacency
from .model import PlackettLuce, PlackettLuceModel, Coef, ItemPar, SummaryPlackettLuce
from .pladmm import pladmm, PLADMM, model_spec
from .pltree import pltree, PLTree, plfit, mob_control, nodeids, node_rules
from .qvcalc import QV, qvcalc_default
from .preflib import read_soc, read_soi, read_toc, read_toi, Preflib
from .generics import (coef, vcov, summary, logLik, deviance, AIC, BIC, itempar,
                       qvcalc, fitted, simulate, estfun, predict, nobs, anova)
from . import datasets

__version__ = "0.4.5.0"
