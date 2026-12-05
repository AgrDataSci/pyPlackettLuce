"""Example data sets of the R package PlackettLuce.

* ``beans``: tricot trials of bean varieties in Nicaragua (van Etten et al. 2019)
* ``nascar``: results of the 2002 NASCAR season (Hunter 2004)
* ``pudding``: paired comparisons of chocolate puddings (Davidson 1970)
* ``salad``: rankings of four salad dressings (Critchlow and Fligner 1991)

Each function returns a new copy, so it is safe to modify the result.
"""
from __future__ import annotations

from importlib import resources

import numpy as np
import pandas as pd

__all__ = ["beans", "nascar", "pudding", "salad", "extdata"]


def _path(name):
    return resources.files("pyplackettluce").joinpath("data", name)


def extdata(name):
    """Path of a file shipped with the package (``system.file("extdata")``),
    for example the PrefLib files ``netflix.soc`` or ``skaters.toc``."""
    return str(_path(name))


def beans():
    """Preferred bean varieties in Nicaragua.

    Farmers tried three of ten bean varieties, ranked them from best to
    worst and compared each with their local variety, over five seasons.
    842 rows and 14 columns: ``variety_a``, ``variety_b``, ``variety_c``,
    ``best``, ``worst``, ``var_a``, ``var_b``, ``var_c``, ``season`` (a
    categorical in season order), ``year``, ``maxTN``, ``lon``, ``lat`` and
    ``planting_date``.

    Source: van Etten, J. et al. (2019) PNAS 116 (10), 4194-4199,
    doi:10.1073/pnas.1813720116.
    """
    with _path("beans.csv").open() as f:
        df = pd.read_csv(f)
    df["season"] = pd.Categorical(df["season"], categories=[
        "Po - 15", "Ap - 15", "Pr - 16", "Po - 16", "Ap - 16"])
    df["planting_date"] = pd.to_datetime(df["planting_date"])
    return df


def nascar():
    """Results of the 36 races of the 2002 NASCAR season.

    A data frame of orderings, one row per race and columns ``rank1`` to
    ``rank43`` holding driver codes (0 where fewer drivers raced). The
    driver names are in ``df.attrs["drivers"]``, so
    ``as_rankings(df, input="orderings", items=df.attrs["drivers"])``
    builds the rankings, as in R.

    Source: Hunter, D. R. (2004) Annals of Statistics 32 (1), 384-406.
    """
    with _path("nascar.csv").open() as f:
        df = pd.read_csv(f).fillna(0).astype(int)
    with _path("nascar_drivers.txt").open(encoding="utf-8") as f:
        drivers = [ln.rstrip("\n") for ln in f]
    df.attrs["drivers"] = drivers
    return df


def pudding():
    """Paired comparisons of six chocolate puddings, with ties.

    Columns ``i`` and ``j`` (the brands compared), ``r_ij`` (number of
    comparisons), ``w_ij`` and ``w_ji`` (wins of each brand) and ``t_ij``
    (ties).

    Source: Davidson, R. R. (1970) JASA 65, 317-328.
    """
    with _path("pudding.csv").open() as f:
        return pd.read_csv(f)


def salad():
    """Rankings of four salad dressings (A to D) by 32 judges.

    Source: Critchlow, D. E. and Fligner, M. A. (1991) Psychometrika 56,
    517-533.
    """
    with _path("salad.csv").open() as f:
        return pd.read_csv(f)
