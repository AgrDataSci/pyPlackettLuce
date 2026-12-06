"""Log-likelihood of the Plackett-Luce model with ties.

A ranking is a sequence of choices. At each stage a set S of tied items is
chosen from the remaining alternatives A with probability

    delta_|S| * prod(alpha_i, i in S) ** (1 / |S|) / Z(A)

where Z(A) sums the same term over every subset T of A whose size is an
observed tie order (delta_1 = 1). This is the model of Turner et al. (2020).
The sums over subsets are elementary symmetric polynomials of
alpha ** (1 / d), computed by dynamic programming, so the cost grows with
the size of a choice set and not with the number of its subsets.

Every function is analytic in the parameters and accepts complex input, so
exact Hessians come from complex-step differentiation of the gradient.
"""
from __future__ import annotations

import numpy as np


def esp_loo(x, d):
    """Elementary symmetric polynomial e_d by row, and leave-one-out e_{d-1}.

    ``x`` has shape (m, n). Returns ``(E, L)`` where ``E`` has shape (m,) and
    ``L[:, i]`` is e_{d-1} of the row without column i.
    """
    m, n = x.shape
    P = np.zeros((n + 1, m, d + 1), dtype=x.dtype)
    P[0, :, 0] = 1.0
    for k in range(n):
        P[k + 1] = P[k]
        P[k + 1, :, 1:] += x[:, k, None] * P[k, :, :-1]
    S = np.zeros((n + 1, m, d), dtype=x.dtype)
    S[n, :, 0] = 1.0
    for k in range(n - 1, -1, -1):
        S[k] = S[k + 1]
        S[k, :, 1:] += x[:, k, None] * S[k + 1, :, :-1]
    L = np.zeros((m, n), dtype=x.dtype)
    for a in range(d):
        L += (P[:n, :, a] * S[1:, :, d - 1 - a]).T
    return P[n, :, d], L


def _bincount(idx, weights, n):
    """np.bincount that keeps complex weights (for complex-step
    derivatives)."""
    weights = np.asarray(weights)
    if np.iscomplexobj(weights):
        return (np.bincount(idx, weights=weights.real, minlength=n)
                + 1j * np.bincount(idx, weights=weights.imag, minlength=n))
    return np.bincount(idx, weights=weights, minlength=n)


def set_terms(L, ld, tie_orders):
    """log Z and expectations for choice sets of one size.

    Parameters
    ----------
    L : array (m, n)
        Log-worths of the items in each set.
    ld : array (T,)
        Log tie parameters, one per tie order.
    tie_orders : list of int
        Tie orders (each > 1).

    Returns
    -------
    logZ : (m,)
    EA : (m, n) derivative of log Z with respect to each log-worth
    EB : (m, T) derivative of log Z with respect to each log tie parameter
    """
    m, n = L.shape
    shift = np.real(L).max(axis=1)
    Ls = L - shift[:, None]
    x1 = np.exp(Ls)
    Z = x1.sum(axis=1)
    gZ = x1.copy()
    EBn = np.zeros((m, len(tie_orders)), dtype=L.dtype)
    for j, d in enumerate(tie_orders):
        if d > n:
            continue
        x = np.exp(Ls / d)
        E, loo = esp_loo(x, d)
        t = np.exp(ld[j]) * E
        Z = Z + t
        gZ = gZ + np.exp(ld[j]) * x * loo / d
        EBn[:, j] = t
    return np.log(Z) + shift, gZ / Z[:, None], EBn / Z[:, None]


class Design:
    """The choices implied by a set of rankings, fixed once.

    Weights per ranking are applied later by :meth:`data`, so subsets of
    rankings (for example the nodes of a tree) reuse the same structure.
    """

    def __init__(self, mat):
        mat = np.asarray(mat, dtype=np.int64)
        self.mat = mat
        self.n_rankings, self.n_items = mat.shape
        choice_rank, choice_set, choice_size, chosen, chosen_ptr = [], [], [], [], [0]
        set_id = {}
        sets = []
        for i, r in enumerate(mat):
            top = r.max()
            for k in range(1, top + 1):
                alt = np.flatnonzero(r >= k)
                if len(alt) < 2:
                    continue
                ch = np.flatnonzero(r == k)
                if len(ch) == 0:
                    continue
                key = alt.tobytes()
                if key not in set_id:
                    set_id[key] = len(sets)
                    sets.append(alt)
                choice_rank.append(i)
                choice_set.append(set_id[key])
                choice_size.append(len(ch))
                chosen.extend(ch.tolist())
                chosen_ptr.append(len(chosen))
        self.choice_rank = np.array(choice_rank, dtype=np.int64)
        self.choice_set = np.array(choice_set, dtype=np.int64)
        self.choice_size = np.array(choice_size, dtype=np.int64)
        self.chosen = np.array(chosen, dtype=np.int64)
        self.chosen_ptr = np.array(chosen_ptr, dtype=np.int64)
        self.chosen_choice = np.repeat(np.arange(len(choice_rank)), np.diff(self.chosen_ptr))
        self.sets = sets
        self.set_size = np.array([len(s) for s in sets], dtype=np.int64)

    def data(self, weights=None, npseudo=0.0, tie_orders=None, adherence=None, ranker=None):
        """Sufficient statistics for given ranking weights, and optionally
        an adherence per ranker (``ranker`` gives the ranker of each
        ranking, 0-based)."""
        return FitData(self, weights, npseudo, tie_orders, adherence, ranker)


class FitData:
    """Sufficient statistics and likelihood for one set of ranking weights.

    The parameter vector ``theta`` holds the log-worths of the items (plus
    the hypothetical item when ``npseudo > 0``) followed by the log tie
    parameters.
    """

    def __init__(self, design, weights, npseudo, tie_orders, adherence=None, ranker=None):
        self.design = design
        N = design.n_items
        w = np.ones(design.n_rankings) if weights is None else np.asarray(weights, dtype=float)
        self.weights = w
        cw = w[design.choice_rank]
        self.cw = cw
        active = cw > 0
        if tie_orders is None:
            tie_orders = sorted(set(design.choice_size[active & (design.choice_size > 1)].tolist()))
        self.tie_orders = list(tie_orders)
        self.N = N
        self.npseudo = float(npseudo)
        self.M = N + (1 if npseudo > 0 else 0)
        T = len(self.tie_orders)
        self.T = T
        size = design.choice_size
        # B: weighted count of item i in chosen sets, divided by set size
        per_item = cw[design.chosen_choice] / size[design.chosen_choice]
        B = np.bincount(design.chosen, weights=per_item, minlength=N)
        tpos = {d: j for j, d in enumerate(self.tie_orders)}
        C = np.zeros(T)
        for d, j in tpos.items():
            C[j] = cw[size == d].sum()
        self.adherence = None
        if adherence is None:
            W = np.bincount(design.choice_set, weights=cw, minlength=len(design.sets))
            groups = {}
            for s, (alt, wt) in enumerate(zip(design.sets, W)):
                if wt > 0:
                    groups.setdefault(len(alt), ([], []))
                    groups[len(alt)][0].append(alt)
                    groups[len(alt)][1].append(wt)
            self.groups = [(np.array(a), np.array(b), None) for a, b in groups.values()]
        else:
            # adherence: sets are merged within a ranker only, as in R
            self.ranker = np.asarray(ranker, dtype=np.int64)
            self.n_rankers = len(adherence)
            self.adherence = np.asarray(adherence, dtype=float)
            r_choice = self.ranker[design.choice_rank]
            keys = {}
            gw, gset, grk = [], [], []
            for c in np.flatnonzero(active):
                key = (design.choice_set[c], r_choice[c])
                if key not in keys:
                    keys[key] = len(gw)
                    gw.append(0.0)
                    gset.append(key[0])
                    grk.append(key[1])
                gw[keys[key]] += cw[c]
            groups = {}
            for sid, wt, rk in zip(gset, gw, grk):
                alt = design.sets[sid]
                g = groups.setdefault(len(alt), ([], [], []))
                g[0].append(alt)
                g[1].append(wt)
                g[2].append(rk)
            self.groups = [(np.array(a), np.array(b), np.array(c)) for a, b, c in groups.values()]
            # chosen items: weight / size and ranker, for B and the
            # adherence score
            self.ch_item = design.chosen
            self.ch_wos = per_item
            self.ch_ranker = r_choice[design.chosen_choice]
            B = np.bincount(design.chosen, weights=per_item * self.adherence[self.ch_ranker],
                            minlength=N)
        if self.npseudo > 0:
            ghost = N
            B = np.append(B + self.npseudo, N * self.npseudo)
            pairs = np.array([[i, ghost] for i in range(N)])
            self.groups.append((pairs, np.full(N, 2 * self.npseudo), None))
        self.B = B
        self.C = C
        self.n_choices = cw[active].sum()

    # -- likelihood --------------------------------------------------------
    def loglik_grad(self, theta):
        if self.adherence is not None:
            return self.loglik_grad_adherence(theta, self.adherence)[:2]
        M = self.M
        lam, ld = theta[:M], theta[M:]
        ll = self.B @ lam + self.C @ ld
        grad = np.concatenate([self.B, self.C]).astype(theta.dtype)
        for idx, w, _ in self.groups:
            logZ, EA, EB = set_terms(lam[idx], ld, self.tie_orders)
            ll = ll - w @ logZ
            vals = -(w[:, None] * EA)
            grad[:M] += _bincount(idx.ravel(), vals.ravel(), M)
            grad[M:] -= w @ EB
        return ll, grad

    def loglik_grad_adherence(self, theta, adherence):
        """Log-likelihood and its gradient with an adherence per ranker:
        each worth enters as alpha ** a, a set of k tied items as
        (prod alpha) ** (a / k). Returns the log-likelihood, the gradient
        for theta and the gradient for the log-adherence of each ranker."""
        M = self.M
        lam, ld = theta[:M], theta[M:]
        a = adherence
        dtype = np.result_type(theta.dtype, np.asarray(a).dtype)
        wa = self.ch_wos * a[self.ch_ranker]
        B = _bincount(self.ch_item, wa, self.N)
        if self.npseudo > 0:
            B = np.append(B + self.npseudo, self.N * self.npseudo)
        ll = B @ lam + self.C @ ld
        grad = np.concatenate([B, self.C]).astype(dtype)
        # Z_r: weighted mean log-worth of the chosen sets of each ranker
        Zr = _bincount(self.ch_ranker, self.ch_wos * lam[self.ch_item], self.n_rankers)
        gu = Zr.astype(dtype)
        for idx, w, rk in self.groups:
            ag = np.ones(len(w)) if rk is None else a[rk]
            L = ag[:, None] * lam[idx]
            logZ, EA, EB = set_terms(L, ld, self.tie_orders)
            ll = ll - w @ logZ
            vals = -(w[:, None] * ag[:, None] * EA)
            grad[:M] += _bincount(idx.ravel(), vals.ravel(), M)
            grad[M:] -= w @ EB
            if rk is not None:
                gu = gu - _bincount(rk, w * np.sum(lam[idx] * EA, axis=1), self.n_rankers)
        return ll, grad, gu * a

    def loglik(self, theta):
        return self.loglik_grad(theta)[0]

    def ranker_scores(self, theta, adherence):
        """Gradient of each ranker's log-likelihood with respect to the
        log-worths (rankers x items), for the expected information."""
        M = self.M
        lam, ld = theta[:M], theta[M:]
        a = adherence
        S = np.zeros((self.n_rankers, M))
        np.add.at(S, (self.ch_ranker, self.ch_item), self.ch_wos * a[self.ch_ranker])
        for idx, w, rk in self.groups:
            if rk is None:
                continue
            ag = a[rk]
            _, EA, _ = set_terms(ag[:, None] * lam[idx], ld, self.tie_orders)
            np.add.at(S, (np.repeat(rk, idx.shape[1]), idx.ravel()),
                      -(w * ag)[:, None].repeat(idx.shape[1], 1).ravel() * EA.ravel())
        return S

    def adherence_information(self, theta, adherence, h=1e-30):
        """Second derivatives involving log-adherence by complex steps:
        the Hessian for theta, the cross derivatives (rankers x theta) and
        the diagonal for log-adherence, which is separable by ranker."""
        p = len(theta)
        a = np.asarray(adherence, float)
        Htt = np.zeros((p, p))
        Hut = np.zeros((self.n_rankers, p))
        base = np.asarray(theta, dtype=complex)
        for j in range(p):
            t = base.copy()
            t[j] += 1j * h
            _, g, gu = self.loglik_grad_adherence(t, a)
            Htt[:, j] = g.imag / h
            Hut[:, j] = gu.imag / h
        _, _, gu = self.loglik_grad_adherence(base, a * np.exp(1j * h))
        Huu = gu.imag / h
        return 0.5 * (Htt + Htt.T), Hut, Huu

    def hessian(self, theta, h=1e-30):
        """Exact Hessian by complex-step differentiation of the gradient."""
        p = len(theta)
        H = np.zeros((p, p))
        base = np.asarray(theta, dtype=complex)
        for j in range(p):
            t = base.copy()
            t[j] += 1j * h
            H[:, j] = self.loglik_grad(t)[1].imag / h
        return 0.5 * (H + H.T)

    # -- per ranking scores ----------------------------------------------
    def estfun(self, theta):
        """Score contributions of each ranking (rows) for each parameter.

        Columns are the log-worths of the real items followed by the log tie
        parameters. Contributions are multiplied by the ranking weights, as
        ``estfun.PlackettLuce`` does in R.
        """
        d = self.design
        N, M, T = self.N, self.M, self.T
        lam, ld = theta[:M], theta[M:]
        nr = d.n_rankings
        A = np.zeros((nr, N))
        size = d.choice_size
        if self.adherence is not None:
            return self._estfun_adherence(theta)
        np.add.at(A, (d.choice_rank[d.chosen_choice], d.chosen), 1.0 / size[d.chosen_choice])
        B = np.zeros((nr, T))
        tpos = {k: j for j, k in enumerate(self.tie_orders)}
        for c, s in enumerate(size):
            if s > 1 and s in tpos:
                B[d.choice_rank[c], tpos[s]] += 1.0
        # expectations per unique set
        EA_set = {}
        EB_set = np.zeros((len(d.sets), T))
        by_size = {}
        for sid, alt in enumerate(d.sets):
            by_size.setdefault(len(alt), []).append(sid)
        for n, sids in by_size.items():
            idx = np.array([d.sets[s] for s in sids])
            _, EA, EB = set_terms(lam[idx], ld, self.tie_orders)
            for k, s in enumerate(sids):
                EA_set[s] = EA[k]
            EB_set[sids] = EB
        for c in range(len(d.choice_rank)):
            s = d.choice_set[c]
            i = d.choice_rank[c]
            A[i, d.sets[s]] -= EA_set[s]
            B[i] -= EB_set[s]
        w = self.weights[:, None]
        return np.hstack([A * w, B * w])

    def _estfun_adherence(self, theta):
        """Score contributions per ranking with adherence: the log-worths
        of a ranking enter multiplied by its ranker's adherence."""
        d = self.design
        N, M, T = self.N, self.M, self.T
        lam, ld = theta[:M], theta[M:]
        nr = d.n_rankings
        a_rank = self.adherence[self.ranker]
        size = d.choice_size
        A = np.zeros((nr, N))
        np.add.at(A, (d.choice_rank[d.chosen_choice], d.chosen),
                  a_rank[d.choice_rank[d.chosen_choice]] / size[d.chosen_choice])
        B = np.zeros((nr, T))
        tpos = {k: j for j, k in enumerate(self.tie_orders)}
        for c, s_ in enumerate(size):
            if s_ > 1 and s_ in tpos:
                B[d.choice_rank[c], tpos[s_]] += 1.0
        by_size = {}
        for c in range(len(d.choice_rank)):
            by_size.setdefault(len(d.sets[d.choice_set[c]]), []).append(c)
        for n, cs in by_size.items():
            cs = np.array(cs)
            idx = np.array([d.sets[d.choice_set[c]] for c in cs])
            ac = a_rank[d.choice_rank[cs]]
            _, EA, EB = set_terms(ac[:, None] * lam[idx], ld, self.tie_orders)
            np.add.at(A, (np.repeat(d.choice_rank[cs], n), idx.ravel()),
                      -(ac[:, None] * EA).ravel())
            np.add.at(B, d.choice_rank[cs], -EB)
        w = self.weights[:, None]
        return np.hstack([A * w, B * w])

    # -- fitted probabilities ----------------------------------------------
    def choice_probabilities(self, theta):
        """Probability of each observed choice."""
        d = self.design
        M = self.M
        lam, ld = theta[:M], theta[M:]
        logZ = np.zeros(len(d.sets))
        by_size = {}
        for sid, alt in enumerate(d.sets):
            by_size.setdefault(len(alt), []).append(sid)
        for n, sids in by_size.items():
            idx = np.array([d.sets[s] for s in sids])
            lz, _, _ = set_terms(lam[idx], ld, self.tie_orders)
            logZ[sids] = lz
        tpos = {k: j for j, k in enumerate(self.tie_orders)}
        out = np.zeros(len(d.choice_rank))
        for c in range(len(d.choice_rank)):
            ch = d.chosen[d.chosen_ptr[c]:d.chosen_ptr[c + 1]]
            num = lam[ch].mean()
            if len(ch) > 1:
                num += ld[tpos[len(ch)]]
            out[c] = np.exp(num - logZ[d.choice_set[c]])
        return out
