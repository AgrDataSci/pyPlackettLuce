"""Read PrefLib files (``read.soc``, ``read.soi``, ``read.toc``, ``read.toi``).

PrefLib (https://www.preflib.org) distributes preference data in four
formats: strict orders of complete (soc) or incomplete (soi) lists, and
orders with ties of complete (toc) or incomplete (toi) lists.
"""
from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd

from .rankings import as_rankings

__all__ = ["read_soc", "read_soi", "read_toc", "read_toi", "Preflib"]


class Preflib(pd.DataFrame):
    """Data read from a PrefLib file: a ``Freq`` column followed by ``Rank 1``,
    ``Rank 2``, ... holding item codes. Item names are in ``attrs["items"]``."""

    _metadata = []

    @property
    def _constructor(self):
        return Preflib

    def _as_aggregated_rankings(self, **kwargs):
        cols = list(self.columns)
        if cols != ["Freq"] + [f"Rank {k}" for k in range(1, len(cols))]:
            raise ValueError('`x` is not a valid "preflib" object')
        items = self.attrs["items"]
        orders = self.iloc[:, 1:].to_numpy(dtype=object).tolist()
        res = as_rankings(orders, input="orderings", items=list(items.values()), **kwargs)
        from .rankings import AggregatedRankings
        return AggregatedRankings(res, self["Freq"].to_numpy(dtype=float))


def _read(file, ties=False):
    with open(file, encoding="utf-8") as f:
        lines = [ln.rstrip("\n") for ln in f]
    meta = [ln for ln in lines if ln.startswith("#")]
    body = [ln for ln in lines if not ln.startswith("#") and ln.strip()]
    names = {}
    for ln in meta:
        m = re.match(r"^# ALTERNATIVE NAME ([0-9]+): (.*)$", ln)
        if m:
            names[m.group(1)] = m.group(2)
    rows = []
    for ln in body:
        count, rest = ln.split(":", 1)
        cells = []
        for tok in re.findall(r"\s*(\{[^}]*\}|[^,{]+)", rest):
            tok = tok.strip()
            if tok.startswith("{"):
                inner = [int(v) for v in tok[1:-1].split(",") if v.strip()]
                cells.append(inner if ties else inner)
            elif tok:
                cells.append(int(tok))
        rows.append([float(count)] + cells)
    width = max(len(r) for r in rows)
    rows = [r + [np.nan] * (width - len(r)) for r in rows]
    df = Preflib(rows, columns=["Freq"] + [f"Rank {k}" for k in range(1, width)])
    # as R: names by code 1..max code, empty where a code has no name
    n_max = max((int(k) for k in names), default=0)
    names = {str(k): names.get(str(k), "") for k in range(1, n_max + 1)}
    df.attrs["items"] = names
    observed = set()
    for r in rows:
        for c in r[1:]:
            if isinstance(c, list):
                observed.update(c)
            elif not (isinstance(c, float) and np.isnan(c)):
                observed.add(int(c))
    unnamed = sorted(str(o) for o in observed if str(o) not in names)
    if unnamed:
        warnings.warn("Corrupt file. Items with no name:\n" + ", ".join(unnamed[:10]))
    return df


def read_soc(file):
    """Read strict orders of complete lists (``read.soc``)."""
    return _read(file)


def read_soi(file):
    """Read strict orders of incomplete lists (``read.soi``)."""
    return _read(file)


def read_toc(file):
    """Read orders with ties of complete lists (``read.toc``)."""
    return _read(file, ties=True)


def read_toi(file):
    """Read orders with ties of incomplete lists (``read.toi``)."""
    return _read(file, ties=True)
