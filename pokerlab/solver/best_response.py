"""How exploitable is the trained solver? And what is each action worth?

Exact exploitability of full heads-up no-limit is out of reach on a laptop
(it took the Alberta group's local best response work to even bound it).
Inside our abstraction we can do the next best thing: train a best
response against the frozen solver policy and measure what it wins.
That number is a *lower bound* on the solver's exploitability within the
abstract game: a perfect adversary wins at least this much.

The same sampled rollouts give the expected value of each action at a
decision point, which feeds the "EV by action" view.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

from .tree import CHANCE, DECISION, FOLD_END, MAXA, SHOWDOWN


@njit(cache=True)
def _terminal(node, seat, sd, kind, t0, t1, folder):
    k = kind[node]
    if k == FOLD_END:
        tt = t0[node] if seat == 0 else t1[node]
        to = t1[node] if seat == 0 else t0[node]
        return -float(tt) if folder[node] == seat else float(to)
    s = sd if seat == 0 else -sd
    if s > 0:
        return float(t1[node] if seat == 0 else t0[node])
    if s < 0:
        return -float(t0[node] if seat == 0 else t1[node])
    return 0.0


@njit(cache=True)
def _sample(row, na):
    x = np.random.random()
    acc = 0.0
    for a in range(na):
        acc += row[a]
        if x <= acc:
            return a
    return na - 1


@njit(cache=True)
def br_traverse(node, br, bk, sd, kind, player, street, nact, child, t0, t1, folder,
                info_base, policy, regret):
    k = kind[node]
    if k == FOLD_END or k == SHOWDOWN:
        return _terminal(node, br, sd, kind, t0, t1, folder)
    if k == CHANCE:
        return br_traverse(child[node, 0], br, bk, sd, kind, player, street, nact, child, t0,
                           t1, folder, info_base, policy, regret)
    p = player[node]
    na = nact[node]
    I = info_base[node] + bk[p, street[node]]
    if p == br:
        # play the current best guess (argmax of accumulated advantage), explore all
        u = np.empty(MAXA)
        best = 0
        for a in range(na):
            u[a] = br_traverse(child[node, a], br, bk, sd, kind, player, street, nact, child,
                               t0, t1, folder, info_base, policy, regret)
            if regret[I, a] > regret[I, best]:
                best = a
        for a in range(na):
            regret[I, a] += u[a]
        return u[best]
    a = _sample(policy[I], na)
    return br_traverse(child[node, a], br, bk, sd, kind, player, street, nact, child, t0, t1,
                       folder, info_base, policy, regret)


@njit(parallel=True, cache=True)
def train_br(iters, threads, seed, br, buckets, signs, kind, player, street, nact, child,
             t0, t1, folder, info_base, policy, regret):
    for th in prange(threads):
        np.random.seed(seed + th)
        for i in range(iters):
            d = np.random.randint(buckets.shape[0])
            br_traverse(0, br, buckets[d], signs[d], kind, player, street, nact, child, t0, t1,
                        folder, info_base, policy, regret)


@njit(cache=True)
def rollout(node, bk, sd, kind, player, street, nact, child, t0, t1, folder, info_base,
            pol0, pol1):
    """One sampled playout; seat 0 uses pol0, seat 1 uses pol1. Returns seat-0 chips."""
    while True:
        k = kind[node]
        if k == FOLD_END or k == SHOWDOWN:
            return _terminal(node, 0, sd, kind, t0, t1, folder)
        if k == CHANCE:
            node = child[node, 0]
            continue
        p = player[node]
        I = info_base[node] + bk[p, street[node]]
        row = pol0[I] if p == 0 else pol1[I]
        node = child[node, _sample(row, nact[node])]


@njit(parallel=True, cache=True)
def play_many(n, threads, seed, buckets, signs, kind, player, street, nact, child, t0, t1,
              folder, info_base, pol0, pol1):
    out = np.zeros((threads, 2))
    per = n // threads
    for th in prange(threads):
        np.random.seed(seed + th)
        s = 0.0
        s2 = 0.0
        for i in range(per):
            d = np.random.randint(buckets.shape[0])
            v = rollout(0, buckets[d], signs[d], kind, player, street, nact, child, t0, t1,
                        folder, info_base, pol0, pol1)
            s += v
            s2 += v * v
        out[th, 0] = s
        out[th, 1] = s2
    return out.sum(0)


def pure_from_regret(tree, regret):
    pol = np.zeros_like(regret, dtype=np.float32)
    for node in np.where(tree.kind == DECISION)[0]:
        from .mccfr import BUCKETS
        b0 = tree.info_base[node]
        nb = BUCKETS[tree.street[node]]
        na = tree.nact[node]
        best = regret[b0:b0 + nb, :na].argmax(1)
        pol[b0 + np.arange(nb), best] = 1.0
    return pol


def exploitability_lower_bound(tree, policy, lib, iters=2_000_000, eval_hands=2_000_000,
                               threads=4, seed=1):
    """mbb/hand a trained best response wins vs `policy`, averaged over both seats."""
    args = (tree.kind, tree.player, tree.street, tree.nact, tree.child, tree.t0, tree.t1,
            tree.folder, tree.info_base)
    res = {}
    for br in (0, 1):
        regret = np.zeros((tree.n_info, MAXA))
        train_br(iters // threads, threads, seed + 17 * br, br, lib.buckets, lib.signs, *args,
                 policy, regret)
        brp = pure_from_regret(tree, regret)
        p0, p1 = (brp, policy) if br == 0 else (policy, brp)
        s, s2 = play_many(eval_hands, threads, seed + 99 + br, lib.buckets, lib.signs, *args,
                          p0, p1)
        n = (eval_hands // threads) * threads
        mean = s / n * (1 if br == 0 else -1)
        se = np.sqrt(max(s2 / n - (s / n) ** 2, 0) / n)
        res[br] = (mean, se)
    from ..engine import BB
    mbb = (res[0][0] + res[1][0]) / 2 / BB * 1000
    se = np.sqrt(res[0][1] ** 2 + res[1][1] ** 2) / 2 / BB * 1000
    return float(mbb), float(se)


@njit(parallel=True, cache=True)
def action_values(node, seat, deal_ids, kind, player, street, nact, child, t0, t1, folder,
                  info_base, buckets, signs, policy, reps, seed):
    """Mean chips to `seat` of taking each action at `node`, then both sides
    following `policy`, over the given deals. Returns [MAXA, 2] (mean, se)."""
    na = nact[node]
    out = np.zeros((MAXA, 2))
    for a in prange(na):
        np.random.seed(seed + a)
        s = 0.0
        s2 = 0.0
        n = 0
        for d in deal_ids:
            for r in range(reps):
                v = rollout(child[node, a], buckets[d], signs[d], kind, player, street, nact,
                            child, t0, t1, folder, info_base, policy, policy)
                if seat == 1:
                    v = -v
                s += v
                s2 += v * v
                n += 1
        m = s / n
        out[a, 0] = m
        out[a, 1] = np.sqrt(max(s2 / n - m * m, 0.0) / n)
    return out
