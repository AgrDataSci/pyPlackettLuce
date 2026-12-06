"""Adjacency, connectivity, choices, complete and decode."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .rankings import AggregatedRankings, GroupedRankings, Rankings, as_rankings

__all__ = ["adjacency", "connectivity", "choices", "complete", "decode", "Adjacency"]


class Adjacency(pd.DataFrame):
    """Adjacency matrix of wins: entry (i, j) is the weighted number of
    times item i was ranked above item j."""

    @property
    def _constructor(self):
        return Adjacency


def adjacency(object, weights=None):
    """Adjacency matrix of the network of wins (``adjacency`` in R).

    Parameters
    ----------
    object : Rankings or array-like
    weights : array-like, optional
        One weight per ranking.
    """
    if isinstance(object, GroupedRankings):
        object = object.rankings
    if isinstance(object, AggregatedRankings):
        if weights is None:
            weights = object.freq
        object = object.ranking
    if not isinstance(object, Rankings):
        object = as_rankings(object)
    mat = object.matrix
    N = object.n_items
    w = np.ones(len(mat)) if weights is None else np.asarray(weights, dtype=float)
    if len(w) != len(mat):
        raise ValueError("`weights` must have one value per ranking")
    X = np.zeros((N, N))
    nset = mat.max(axis=1) if len(mat) else np.array([], dtype=int)
    for r, wi, m in zip(mat, w, nset):
        for i in range(1, m):
            one = r == i
            two = r > i
            X[np.ix_(one, two)] += wi
    return Adjacency(X, index=object.items, columns=object.items)


def connectivity(x, verbose=True):
    """Strongly connected clusters of the network of wins.

    Returns a dict with ``membership`` (a Series of cluster numbers starting
    at 1), ``csize`` (cluster sizes) and ``no`` (number of clusters), as the
    R function does. The Plackett-Luce model without pseudo-rankings has
    finite estimates only when there is one cluster.
    """
    if not isinstance(x, (Adjacency, pd.DataFrame)):
        x = adjacency(x)
    X = np.asarray(x, dtype=float)
    n, labels = connected_components(csr_matrix(X > 0), directed=True, connection="strong")
    # number clusters as igraph does: in order of first appearance
    remap = {}
    for lab in labels:
        remap.setdefault(lab, len(remap) + 1)
    memb = np.array([remap[lab] for lab in labels])
    if verbose and n > 1:
        print("Network of items is not strongly connected", file=sys.stderr)
    return {
        "membership": pd.Series(memb, index=list(x.columns)),
        "csize": np.bincount(memb)[1:],
        "no": int(n),
    }


def choices(rankings, names=False):
    """Choices implied by rankings (``choices`` in R).

    Returns a data frame with one row per choice, giving the chosen items,
    the alternatives they were chosen from and the ranking number (from 1).
    """
    if isinstance(rankings, GroupedRankings):
        rankings = rankings.rankings
    if not isinstance(rankings, Rankings):
        rankings = as_rankings(rankings)
    mat = rankings.matrix
    opt = rankings.items if names else list(range(1, rankings.n_items + 1))
    rows = []
    for i, r in enumerate(mat):
        for j in range(1, r.max() + 1):
            ch = [opt[k] for k in np.flatnonzero(r == j)]
            alt = [opt[k] for k in np.flatnonzero(r > j - 1)]
            rows.append((ch, alt, i + 1))
    out = pd.DataFrame(rows, columns=["choices", "alternatives", "ranking"])
    out.attrs["nchoices"] = len(rows)
    out.attrs["objects"] = list(rankings.items)
    return out


def complete(orderings, items):
    """Add the missing item to orderings (``complete`` in R).

    For tricot best and worst choices from three items, returns the item in
    the middle position.
    """
    arr = np.asarray(orderings, dtype=object)
    if arr.ndim == 1:
        arr = arr[:, None]
    res = []
    for row in arr:
        used = set()
        for v in row:
            if isinstance(v, (list, tuple)):
                used.update(v)
            elif v is not None and not (isinstance(v, float) and np.isnan(v)):
                used.add(v)
        miss = [it for it in items if it not in used]
        res.append(miss if miss else [np.nan])
    if all(len(r) == 1 for r in res):
        return [r[0] for r in res]
    return res


def decode(orderings, items, code=None):
    """Decode orderings coded relative to each ranker's items (``decode``).

    In tricot, rankers report choices as codes such as "A", "B" and "C".
    ``items`` gives, per row, the item each code stands for.

    Parameters
    ----------
    orderings : DataFrame
        Coded orderings, one column per position.
    items : DataFrame, dict, Series or list
        A data frame with one row per ordering and one column per code, or
        the items used for every ordering: a dict or named Series mapping
        codes to items, as a named vector in R, or a list in code order.
    code : list, optional
        The codes, in the column order of ``items``. Defaults to the column
        names of ``items`` when the orderings hold text, else 1, 2, ...
    """
    orderings = pd.DataFrame(orderings).copy()
    per_row = isinstance(items, pd.DataFrame) or (np.ndim(items) == 2)
    if per_row:
        items_df = pd.DataFrame(items).reset_index(drop=True)
        if len(items_df) != len(orderings):
            raise ValueError("items must be provided for every ordering, nrow(items) should be: "
                             f"{len(orderings)}")
    else:
        named = None
        if isinstance(items, dict):
            named = list(items.keys())
            items_list = list(items.values())
        elif isinstance(items, pd.Series):
            named = list(items.index)
            items_list = items.tolist()
        else:
            items_list = list(items)
    first = orderings.iloc[:, 0]
    is_char = first.map(lambda v: isinstance(v, str)).any()
    if code is None:
        if is_char:
            code = list(items_df.columns) if per_row else named
            if code is None:
                raise ValueError("`code` is needed to decode text orderings with a list of items")
        else:
            code = list(range(1, (items_df.shape[1] if per_row else len(items_list)) + 1))
    code = list(code)

    def dec(v, i):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return v
        if v not in code:
            return v
        j = code.index(v)
        return items_df.iat[i, j] if per_row else items_list[j]

    orderings = orderings.reset_index(drop=True)
    for k, col in enumerate(orderings.columns):
        new = []
        for i, v in enumerate(orderings[col]):
            if isinstance(v, (list, tuple)):
                new.append([dec(u, i) for u in v])
            else:
                new.append(dec(v, i))
        missing = [i + 1 for i, (a, b) in enumerate(zip(new, orderings[col]))
                   if (a is None or (isinstance(a, float) and np.isnan(a)))
                   != (b is None or (isinstance(b, float) and np.isnan(b)))]
        if missing:
            raise ValueError(f"Rank {k + 1} item(s) missing for orderings: {missing}")
        orderings[col] = new
    return orderings
