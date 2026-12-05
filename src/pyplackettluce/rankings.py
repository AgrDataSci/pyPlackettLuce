"""Rankings, aggregated rankings and grouped rankings.

Python equivalents of ``rankings``, ``as.rankings``, ``aggregate``,
``group``, ``freq`` and the related methods of the R package PlackettLuce.
Rankings are stored as dense integer ranks, one row per ranking and one
column per item, where 0 means the item was not ranked.
"""
from __future__ import annotations

import sys
import warnings
from numbers import Number

import numpy as np
import pandas as pd

__all__ = [
    "Rankings",
    "AggregatedRankings",
    "GroupedRankings",
    "rankings",
    "as_rankings",
    "as_aggregated_rankings",
    "as_grouped_rankings",
    "aggregate",
    "group",
    "freq",
    "rbind",
    "is_na",
    "na_omit",
]


def _message(text, verbose=True):
    """Equivalent of R's message(): a note on stderr, not a warning."""
    if verbose:
        print(text, file=sys.stderr)


def _is_missing(v):
    if v is None:
        return True
    if isinstance(v, str):
        return v == ""
    if isinstance(v, (list, tuple, np.ndarray)):
        return False
    try:
        return bool(pd.isna(v))
    except (TypeError, ValueError):
        return False


def check_dense(x, verbose=True):
    """Recode rankings to dense form and empty rankings of a single item.

    Mirrors the internal ``checkDense`` of the R package.
    """
    x = np.array(x, dtype=float)
    x[np.isnan(x)] = 0
    x = x.astype(np.int64)
    pos = x > 0
    n_rank = np.array([len(np.unique(r[r > 0])) for r in x])
    max_rank = x.max(axis=1) if x.shape[1] else np.zeros(len(x), int)
    bad = (max_rank != n_rank) & (n_rank > 1)
    if bad.any():
        _message("Recoded rankings that are not in dense form", verbose)
        for i in np.flatnonzero(bad):
            r = x[i]
            p = r > 0
            _, inv = np.unique(r[p], return_inverse=True)
            r[p] = inv + 1
            x[i] = r
    omit = pos.sum(axis=1) == 1
    if omit.any():
        _message("Rankings with only 1 item set to `NA`", verbose)
        x[omit] = 0
    return x


class Rankings:
    """A set of rankings of the same items.

    Each row is one ranking and each column one item. A value of 1 is the
    best rank, equal values are ties and 0 means the item was not ranked.
    Use :func:`as_rankings` or :func:`rankings` to build one.

    Parameters
    ----------
    matrix : array of int, shape (n_rankings, n_items)
        Dense ranks.
    items : list of str
        Item names, one per column.
    rownames : list, optional
        Names of the rankings.
    """

    def __init__(self, matrix, items, rownames=None):
        matrix = np.asarray(matrix, dtype=np.int64)
        if matrix.ndim != 2:
            raise ValueError("rankings must be a two dimensional matrix")
        items = [str(i) for i in items]
        if len(items) != matrix.shape[1]:
            raise ValueError("`items` must give one name per column")
        self._mat = matrix
        self.items = items
        self.rownames = None if rownames is None else list(rownames)

    # -- basic protocol ------------------------------------------------
    @property
    def matrix(self):
        """The dense rank matrix (``unclass(R)`` in R)."""
        return self._mat

    @property
    def shape(self):
        return self._mat.shape

    @property
    def n_items(self):
        return self._mat.shape[1]

    def __len__(self):
        return self._mat.shape[0]

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self._mat, dtype=dtype)

    def __eq__(self, other):
        if not isinstance(other, Rankings):
            return NotImplemented
        return self.items == other.items and np.array_equal(self._mat, other._mat)

    def copy(self):
        return Rankings(self._mat.copy(), list(self.items), self.rownames)

    def __getitem__(self, key):
        """Subset rankings, as ``R[i, ]`` or ``R[i, j]`` in R.

        ``R[i]`` selects rankings. ``R[i, j]`` also selects items, which
        recodes the rankings to dense form and sets rankings left with a
        single item to ``NA``, as in R. Items can be given by name.
        """
        if isinstance(key, tuple):
            i, j = key
        else:
            i, j = key, None
        rows = self._row_index(i)
        mat = self._mat[rows]
        if mat.ndim == 1:
            mat = mat[None, :]
        rn = None if self.rownames is None else [self.rownames[k] for k in np.atleast_1d(rows)]
        if j is None:
            return Rankings(mat.copy(), list(self.items), rn)
        cols = self._col_index(j)
        sub = mat[:, cols]
        items = [self.items[c] for c in cols]
        if len(cols) != self.n_items:
            sub = check_dense(sub, verbose=False)
        return Rankings(sub, items, rn)

    def _row_index(self, i):
        n = len(self)
        if isinstance(i, slice):
            return np.arange(n)[i]
        i = np.asarray(i)
        if i.dtype == bool:
            return np.flatnonzero(i)
        return i

    def _col_index(self, j):
        if isinstance(j, slice):
            return list(range(self.n_items))[j]
        if isinstance(j, (str, Number, np.integer)):
            j = [j]
        j = list(np.asarray(j).tolist()) if not isinstance(j, list) else j
        if len(j) and isinstance(j[0], bool):
            return [k for k, b in enumerate(j) if b]
        out = []
        for v in j:
            if isinstance(v, str):
                if v not in self.items:
                    raise KeyError(f"unknown item {v!r}")
                out.append(self.items.index(v))
            else:
                out.append(int(v))
        return out

    # -- conversions -----------------------------------------------------
    def to_frame(self):
        """Rankings as a data frame of ranks (``as.matrix(R)``)."""
        return pd.DataFrame(self._mat, columns=self.items, index=self.rownames)

    as_matrix = to_frame

    def format(self, width=40):
        """Rankings as text, such as ``"A > B = C"`` (``format(R)``)."""
        out = []
        for r in self._mat:
            keep = r > 0
            if keep.sum() < 2:
                out.append(None)
                continue
            idx = np.flatnonzero(keep)
            idx = idx[np.argsort(r[idx], kind="stable")]
            s = self.items[idx[0]]
            for a, b in zip(idx[:-1], idx[1:]):
                s += (" = " if r[a] == r[b] else " > ") + self.items[b]
            if len(s) > width:
                s = s[: width - 4] + " ..."
            out.append(s)
        return out

    def __repr__(self):
        txt = self.format()
        n = len(txt)
        shown = txt[:20]
        names = self.rownames or [str(k + 1) for k in range(n)]
        lines = [f"{names[k]:>6}  {'NA' if s is None else s}" for k, s in enumerate(shown)]
        if n > 20:
            lines.append(f"... {n - 20} more rankings")
        return "\n".join(lines) if lines else "<0 rankings>"

    # -- R methods -------------------------------------------------------
    def is_na(self):
        """Rankings with no ranked items (``is.na(R)``)."""
        return self._mat.sum(axis=1) == 0

    def aggregate(self, freq=None):
        return aggregate(self, freq=freq)

    def group(self, index):
        return group(self, index)


class AggregatedRankings:
    """Unique rankings with their frequencies (``aggregated_rankings``)."""

    def __init__(self, ranking, freq):
        if not isinstance(ranking, Rankings):
            raise TypeError("`ranking` must be a Rankings object")
        freq = np.asarray(freq, dtype=float)
        if len(freq) != len(ranking):
            raise ValueError("`freq` must have one value per ranking")
        self.ranking = ranking
        self.freq = freq

    @property
    def items(self):
        return self.ranking.items

    @property
    def matrix(self):
        return self.ranking.matrix

    def __len__(self):
        return len(self.ranking)

    def __getitem__(self, key):
        if isinstance(key, tuple):
            i = key[0]
        else:
            i = key
        rows = self.ranking._row_index(i)
        sub = self.ranking[key]
        return aggregate(sub, freq=self.freq[np.atleast_1d(rows)])

    def to_frame(self):
        df = self.ranking.to_frame().reset_index(drop=True)
        df["freq"] = self.freq
        return df

    as_matrix = to_frame

    def __repr__(self):
        df = pd.DataFrame({"ranking": self.ranking.format(), "freq": self.freq})
        df.index = np.arange(1, len(df) + 1)
        return repr(df)


class _GroupRef:
    """One group of a GroupedRankings, so a GroupedRankings can sit in a
    pandas column as ``df.assign(G=G)``, like ``cbind(G, data)`` in R."""

    __slots__ = ("parent", "gid")

    def __init__(self, parent, gid):
        self.parent = parent
        self.gid = gid

    def __repr__(self):
        return self.parent.format()[self.gid] or "NA"


class GroupedRankings:
    """Rankings grouped by a ranker index (``grouped_rankings``).

    Each group holds the rankings given by one ranker, for example the
    best-worst and local check comparisons of one tricot participant.
    ``len(G)`` is the number of groups.
    """

    def __init__(self, rankings, index):
        if not isinstance(rankings, Rankings):
            raise TypeError("`rankings` must be a Rankings object")
        index = np.asarray(index)
        if len(index) != len(rankings):
            raise ValueError("index must be a vector with length equal to rankings")
        index = index.astype(float)
        if np.any(index != np.round(index)) or np.any(index < 1):
            raise ValueError("index must hold positive whole numbers")
        self.rankings = rankings
        self.index = index.astype(np.int64)
        self.n_groups = int(self.index.max()) if len(self.index) else 0

    @property
    def items(self):
        return self.rankings.items

    def __len__(self):
        return self.n_groups

    def __iter__(self):
        for g in range(self.n_groups):
            yield _GroupRef(self, g)

    def _ranking_rows(self, groups):
        """Rows of the rankings matrix for 0-based group ids, in group order."""
        order = []
        for g in groups:
            order.extend(np.flatnonzero(self.index == g + 1).tolist())
        return np.array(order, dtype=np.int64)

    def __getitem__(self, key):
        """Subset groups, as ``G[i]`` in R. ``G[i, j]`` also selects items."""
        if isinstance(key, tuple):
            i, j = key
        else:
            i, j = key, None
        groups = np.arange(self.n_groups)
        if isinstance(i, slice):
            groups = groups[i]
        else:
            i = np.asarray(i)
            groups = np.flatnonzero(i) if i.dtype == bool else np.atleast_1d(i).astype(int)
        rows = self._ranking_rows(groups)
        new_index = np.concatenate(
            [np.full((self.index == g + 1).sum(), k + 1) for k, g in enumerate(groups)]
        ) if len(groups) else np.array([], dtype=np.int64)
        sub = self.rankings[rows] if j is None else self.rankings[rows, j]
        return GroupedRankings(sub, new_index)

    @classmethod
    def from_column(cls, column):
        """Rebuild grouped rankings from a pandas column of group references."""
        vals = list(column)
        if not vals or not all(isinstance(v, _GroupRef) for v in vals):
            raise TypeError("column does not hold grouped rankings")
        parent = vals[0].parent
        if any(v.parent is not parent for v in vals):
            raise ValueError("column mixes groups from different grouped rankings")
        return parent[[v.gid for v in vals]]

    def is_na(self):
        """Groups with no ranked items (``is.na(G)``)."""
        na = self.rankings.is_na()
        out = np.ones(self.n_groups, dtype=bool)
        for g in range(self.n_groups):
            rows = self.index == g + 1
            out[g] = bool(na[rows].all()) if rows.any() else True
        return out

    def format(self, max=2, width=20):
        txt = self.rankings.format(width=width)
        out = []
        for g in range(self.n_groups):
            rows = np.flatnonzero(self.index == g + 1)
            parts = [txt[r] for r in rows[:max]]
            if all(p is None for p in parts):
                out.append(None)
                continue
            s = ", ".join("NA" if p is None else p for p in parts)
            if len(rows) > max:
                s += ", ..."
            out.append(s)
        return out

    def __repr__(self):
        txt = self.format()
        lines = [f"{k + 1:>6}  {'NA' if s is None else s}" for k, s in enumerate(txt[:20])]
        if len(txt) > 20:
            lines.append(f"... {len(txt) - 20} more groups")
        return "\n".join(lines) if lines else "<0 groups>"

    def to_frame(self):
        df = self.rankings.to_frame().reset_index(drop=True)
        df.insert(0, "group", self.index)
        return df


# ---------------------------------------------------------------------------
# constructors
# ---------------------------------------------------------------------------
def _get_column(x, var):
    """Pull a column out of x by name or position (``getID`` in R)."""
    if var is None:
        return x, None
    if isinstance(x, pd.DataFrame):
        if isinstance(var, str):
            col = x[var].to_numpy()
            return x.drop(columns=var), col
        col = x.iloc[:, int(var)].to_numpy()
        return x.drop(columns=x.columns[int(var)]), col
    arr = np.asarray(x, dtype=object)
    col = arr[:, int(var)]
    return np.delete(arr, int(var), axis=1), col


def as_rankings(x, input="rankings", freq=None, index=None, aggregate=False,
                items=None, verbose=True):
    """Convert a matrix or data frame to rankings (``as.rankings`` in R).

    Parameters
    ----------
    x : array-like, DataFrame, Rankings or GroupedRankings
        With ``input="rankings"``, one column per item holding ranks, with
        0 or missing for unranked items. With ``input="orderings"``, one
        row per ordering listing items from first to last place. A cell can
        hold a list of items to record a tie.
    input : {"rankings", "orderings"}
    freq : str or int, optional
        Column of ``x`` holding frequencies. Returns aggregated rankings.
    index : str or int, optional
        Column of ``x`` holding a grouping index. Returns grouped rankings.
    aggregate : bool
        Aggregate the rankings, returning unique rankings and frequencies.
    items : list, optional
        Item names. For orderings coded as numbers, the names of the codes.
        For orderings of names, the item set and column order.
    verbose : bool
        Print notes on recoded rankings.
    """
    if isinstance(x, GroupedRankings):
        return x.rankings
    if isinstance(x, Rankings):
        out = x
        if aggregate:
            out = globals()["aggregate"](out)
        return out
    if input not in ("rankings", "orderings"):
        raise ValueError("`input` must be 'rankings' or 'orderings'")
    x, freq_col = _get_column(x, freq)
    x, index_col = _get_column(x, index)
    rownames = None
    if input == "orderings":
        if isinstance(x, pd.DataFrame):
            rownames = None
            arr = x.to_numpy(dtype=object)
        else:
            arr = np.empty((len(x), max(len(r) for r in x) if len(x) else 0), dtype=object)
            arr[:] = None
            for i, r in enumerate(list(x)):
                for k, v in enumerate(list(r)):
                    arr[i, k] = v
        cells = []
        for row in arr:
            out_row = []
            for v in row:
                if isinstance(v, (list, tuple, set, np.ndarray)):
                    vv = [u for u in v if not _is_missing(u) and not (isinstance(u, Number) and u == 0)]
                    out_row.append(vv)
                elif _is_missing(v) or (isinstance(v, Number) and v == 0):
                    out_row.append([])
                else:
                    out_row.append([v])
            cells.append(out_row)
        observed = []
        for row in cells:
            for c in row:
                observed.extend(c)
        numeric = all(isinstance(v, (Number, np.integer, np.floating)) for v in observed) and observed
        if numeric:
            observed = [int(v) for v in observed]
            cells = [[[int(u) for u in c] for c in row] for row in cells]
        code = sorted(set(observed), key=lambda v: (str(type(v)), v))
        if items is None:
            items_out = [str(c) for c in code]
        elif numeric:
            items = list(items)
            unnamed = [c for c in code if not (1 <= c <= len(items))]
            if unnamed:
                raise ValueError("Coded items with no name:\n" + ", ".join(map(str, unnamed[:10])))
            items_out = [str(items[c - 1]) for c in code]
        else:
            items = list(items)
            unnamed = [c for c in code if c not in items]
            if unnamed:
                warnings.warn("Some items not in `items`:\n" + ", ".join(map(str, unnamed[:10]))
                              + "\nUsing observed unique items.")
                items_out = [str(c) for c in code]
            else:
                code = items
                items_out = [str(c) for c in items]
        pos = {c: k for k, c in enumerate(code)}
        mat = np.zeros((len(cells), len(code)), dtype=np.int64)
        for i, row in enumerate(cells):
            for rank, c in enumerate(row, start=1):
                for v in c:
                    if v in pos and mat[i, pos[v]] == 0:
                        mat[i, pos[v]] = rank
        # missing cells inside an ordering leave gaps: close them, but keep
        # single-item rankings, as R does for orderings
        for i, r in enumerate(mat):
            p = r > 0
            if p.any() and r.max() != len(np.unique(r[p])):
                _, inv = np.unique(r[p], return_inverse=True)
                r[p] = inv + 1
        out = Rankings(mat, items_out)
    else:
        if isinstance(x, pd.DataFrame):
            cols = [str(c) for c in x.columns]
            rownames = None if isinstance(x.index, pd.RangeIndex) else list(x.index)
            arr = x.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        else:
            arr = np.asarray(x, dtype=object)
            try:
                arr = np.array(
                    [[np.nan if _is_missing(v) else float(v) for v in row] for row in arr],
                    dtype=float,
                ).reshape(arr.shape)
            except (TypeError, ValueError):
                raise ValueError("values should be numeric ranks for `input = rankings`")
            cols = None
        if arr.ndim != 2:
            raise ValueError("`x` must be two dimensional")
        if np.any(arr[~np.isnan(arr)] < 0):
            raise ValueError("ranks must be non-negative")
        if items is not None:
            cols = [str(i) for i in items]
        if cols is None:
            cols = [str(k + 1) for k in range(arr.shape[1])]
        out = Rankings(check_dense(arr, verbose=verbose), cols, rownames)
    if freq_col is not None:
        out = AggregatedRankings(out, np.asarray(freq_col, dtype=float))
    if aggregate:
        if isinstance(out, AggregatedRankings):
            out = globals()["aggregate"](out.ranking, out.freq)
        else:
            out = globals()["aggregate"](out)
    if index_col is not None:
        out = group(out.ranking if isinstance(out, AggregatedRankings) else out, index_col)
    return out


def rankings(data, id, item, rank, aggregate=False, verbose=True):
    """Rankings from long data, one row per ranked item (``rankings`` in R).

    Records with missing id or item are dropped. Duplicated items within a
    ranking keep the first record when ranks are equal or consecutive, and
    are set to missing otherwise.
    """
    df = data[[id, item, rank]].copy()
    unknown = df[id].isna() | df[item].isna()
    if unknown.any():
        df = df[~unknown]
        _message("Removed records with unknown id or item", verbose)
    key = df[id].astype(str) + ":" + df[item].astype(str)
    dup = key.duplicated().to_numpy()
    if dup.any():
        _message("Duplicated items within rankings: set redundant/inconsistent to `NA`.", verbose)
        ranks = df[rank].to_numpy(dtype=float)
        keyv = key.to_numpy()
        dups = keyv[dup]
        keep = np.array([np.ptp(ranks[keyv == d]) < 2 for d in dups])
        include = ~np.isin(keyv, dups)
        first = ~include & ~dup
        idx_first = np.flatnonzero(first)
        first_keep = np.zeros_like(first)
        for k, d in zip(idx_first, keyv[idx_first]):
            pos = list(dups).index(d)
            first_keep[k] = keep[pos]
        drop = ~include & ~first_keep
        df.loc[df.index[drop], rank] = np.nan
    lev1 = sorted(df[id].unique().tolist(), key=lambda v: (str(type(v)), v))
    lev2 = sorted(df[item].unique().tolist(), key=lambda v: (str(type(v)), v))
    R = np.zeros((len(lev1), len(lev2)))
    p1 = {v: k for k, v in enumerate(lev1)}
    p2 = {v: k for k, v in enumerate(lev2)}
    for a, b, r in zip(df[id], df[item], df[rank]):
        R[p1[a], p2[b]] = 0 if pd.isna(r) else r
    out = Rankings(check_dense(R, verbose=verbose), [str(v) for v in lev2], lev1)
    if aggregate:
        return globals()["aggregate"](out)
    return out


def aggregate(x, freq=None):
    """Aggregate rankings into unique rankings with frequencies.

    Unique rankings keep the order of their first occurrence, as in R.
    """
    if isinstance(x, AggregatedRankings):
        return aggregate(x.ranking, x.freq)
    if not isinstance(x, Rankings):
        x = as_rankings(x)
    mat = x.matrix
    seen = {}
    first = []
    rid = np.empty(len(mat), dtype=np.int64)
    for i, r in enumerate(mat):
        key = r.tobytes()
        if key not in seen:
            seen[key] = len(first)
            first.append(i)
        rid[i] = seen[key]
    w = np.ones(len(mat)) if freq is None else np.asarray(freq, dtype=float)
    f = np.bincount(rid, weights=w, minlength=len(first))
    return AggregatedRankings(Rankings(mat[first].copy(), list(x.items)), f)


def as_aggregated_rankings(x, **kwargs):
    """Convert to aggregated rankings (``as.aggregated_rankings``)."""
    if hasattr(x, "_as_aggregated_rankings"):
        return x._as_aggregated_rankings(**kwargs)
    if isinstance(x, AggregatedRankings):
        return x
    return aggregate(as_rankings(x, **kwargs))


def group(x, index):
    """Group rankings by a ranker index (``group`` in R).

    Parameters
    ----------
    x : Rankings
    index : array-like of int
        Group of each ranking, numbered from 1.
    """
    if isinstance(x, AggregatedRankings):
        raise TypeError("group aggregated rankings after expanding them")
    if not isinstance(x, Rankings):
        x = as_rankings(x)
    index = np.asarray(index)
    if index.ndim != 1 or len(index) != len(x):
        raise ValueError("index must be a vector with length equal to rankings")
    return GroupedRankings(x, index)


def as_grouped_rankings(x, **kwargs):
    """Convert paired comparisons to grouped rankings.

    ``x`` is a data frame or matrix of paired comparisons in the layout of
    psychotools ``paircomp``: one row per subject, one column per pair of
    items in the order (1, 2), (1, 3), (2, 3), (1, 4), ... with 1 when the
    first item wins, -1 when the second wins, 0 for a tie and missing when
    the pair was not compared. Pass the item names as ``labels``.
    """
    if isinstance(x, GroupedRankings):
        return x
    if hasattr(x, "_as_grouped_rankings"):
        return x._as_grouped_rankings()
    labels = kwargs.get("labels")
    arr = np.asarray(x, dtype=float)
    if labels is None:
        raise ValueError("`labels` must give the item names")
    nobj = len(labels)
    pairs = [(i, j) for j in range(nobj) for i in range(j)]
    # psychotools orders pairs as in upper.tri column-wise
    pairs = sorted(pairs, key=lambda p: (p[1], p[0]))
    if arr.shape[1] != len(pairs):
        raise ValueError("the number of columns does not match the number of pairs")
    if np.nanmax(np.abs(arr)) > 1:
        warnings.warn("strength of preference ignored")
        arr = np.sign(arr)
    rows, idx = [], []
    # column-major order, as which(!is.na(x), arr.ind = TRUE) in R
    for k in range(arr.shape[1]):
        for s in range(arr.shape[0]):
            v = arr[s, k]
            if np.isnan(v):
                continue
            r = np.zeros(nobj, dtype=np.int64)
            i, j = pairs[k]
            r[i] = 2 if v == -1 else 1
            r[j] = 2 if v == 1 else 1
            rows.append(r)
            idx.append(s + 1)
    return GroupedRankings(Rankings(np.array(rows), labels), idx)


def freq(x):
    """Frequencies of aggregated rankings, ``None`` otherwise."""
    if isinstance(x, AggregatedRankings):
        return x.freq
    return None


def rbind(*args):
    """Combine rankings, matching items by name (``rbind`` in R)."""
    args = [a.ranking if isinstance(a, AggregatedRankings) else a for a in args]
    aggregated = []
    for a in args:
        if not isinstance(a, Rankings):
            raise TypeError("rbind expects Rankings objects")
    names = [a.items for a in args]
    if all(n == names[0] for n in names):
        mat = np.vstack([a.matrix for a in args])
        return Rankings(mat, names[0])
    labels = sorted(set().union(*map(set, names)))
    blocks = []
    for a in args:
        m = np.zeros((len(a), len(labels)), dtype=np.int64)
        for k, it in enumerate(a.items):
            m[:, labels.index(it)] = a.matrix[:, k]
        blocks.append(m)
    return Rankings(np.vstack(blocks), labels)


def is_na(x):
    """Missing rankings or groups (``is.na`` in R)."""
    return x.is_na()


def na_omit(x):
    """Drop missing rankings (``na.omit`` in R).

    For grouped rankings, drops empty rankings and renumbers the groups.
    """
    if isinstance(x, Rankings):
        keep = ~x.is_na()
        return x[keep]
    if isinstance(x, GroupedRankings):
        keep = ~x.rankings.is_na()
        if keep.all():
            return x
        idx = x.index[keep]
        _, new = np.unique(idx, return_inverse=True)
        # match(index, unique(index)) keeps first-appearance order
        order = {}
        for v in idx:
            order.setdefault(v, len(order) + 1)
        new = np.array([order[v] for v in idx])
        return GroupedRankings(x.rankings[keep], new)
    raise TypeError("unsupported object")
