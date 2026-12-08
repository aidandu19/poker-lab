"""External-sampling Monte Carlo CFR on the abstract heads-up game.

Each iteration samples one deal from a precomputed library (cards are
bucketed once, up front) and walks the betting tree: every action is
explored at the traverser's nodes, one sampled action at the opponent's.
Regrets use regret-matching+ (floored at zero) and the average strategy
is weighted by iteration, the two tricks that made CFR+ fast in the
Alberta group's work. Threads share the tables without locks (Hogwild
style); the occasional lost update is noise MCCFR tolerates.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit, prange

from . import abstraction as ab
from .tree import CHANCE, DECISION, FOLD_END, MAXA, SHOWDOWN, build

BUCKETS = (169, 50, 50, 50)
DATA = Path(__file__).resolve().parents[2] / "data"


@njit(cache=True)
def _strategy(regret, I, na, out):
    s = 0.0
    for a in range(na):
        x = regret[I, a]
        out[a] = x if x > 0 else 0.0
        s += out[a]
    if s > 0:
        for a in range(na):
            out[a] /= s
    else:
        for a in range(na):
            out[a] = 1.0 / na


@njit(cache=True)
def traverse(node, trav, bk, sd, kind, player, street, nact, child, t0, t1, folder,
             info_base, regret, ssum, w):
    k = kind[node]
    if k == FOLD_END:
        tt = t0[node] if trav == 0 else t1[node]
        to = t1[node] if trav == 0 else t0[node]
        return -float(tt) if folder[node] == trav else float(to)
    if k == SHOWDOWN:
        s = sd if trav == 0 else -sd
        if s > 0:
            return float(t1[node] if trav == 0 else t0[node])
        if s < 0:
            return -float(t0[node] if trav == 0 else t1[node])
        return 0.0
    if k == CHANCE:
        return traverse(child[node, 0], trav, bk, sd, kind, player, street, nact, child,
                        t0, t1, folder, info_base, regret, ssum, w)
    p = player[node]
    na = nact[node]
    I = info_base[node] + bk[p, street[node]]
    sig = np.empty(MAXA)
    _strategy(regret, I, na, sig)
    if p == trav:
        u = np.empty(MAXA)
        nu = 0.0
        for a in range(na):
            u[a] = traverse(child[node, a], trav, bk, sd, kind, player, street, nact, child,
                            t0, t1, folder, info_base, regret, ssum, w)
            nu += sig[a] * u[a]
        for a in range(na):
            r = regret[I, a] + u[a] - nu
            regret[I, a] = r if r > 0 else 0.0
        return nu
    for a in range(na):
        ssum[I, a] += w * sig[a]
    x = np.random.random()
    a = 0
    acc = sig[0]
    while x > acc and a < na - 1:
        a += 1
        acc += sig[a]
    return traverse(child[node, a], trav, bk, sd, kind, player, street, nact, child,
                    t0, t1, folder, info_base, regret, ssum, w)


@njit(parallel=True, cache=True)
def run_batch(n_threads, iters_per_thread, t_start, seed, buckets, signs, kind, player,
              street, nact, child, t0, t1, folder, info_base, regret, ssum):
    total = np.zeros(n_threads)
    for th in prange(n_threads):
        np.random.seed(seed + th)
        nd = buckets.shape[0]
        for i in range(iters_per_thread):
            d = np.random.randint(nd)
            it = t_start + i * n_threads + th
            w = float(it)
            for trav in range(2):
                total[th] += traverse(0, trav, buckets[d], signs[d], kind, player, street, nact,
                                      child, t0, t1, folder, info_base, regret, ssum, w)
    return total.sum()


@dataclass
class Library:
    cards: np.ndarray
    feats: np.ndarray
    edges: np.ndarray
    buckets: np.ndarray
    signs: np.ndarray


def make_library(n=600_000, seed=1, n_buckets=BUCKETS[1]) -> Library:
    cards, feats = ab.deal_features(n, seed)
    edges = ab.fit_edges(feats, n_buckets)
    buckets = ab.bucketize(cards, feats, edges, ab.CLASS_LUT)
    signs = ab.showdown_signs(cards)
    return Library(cards, feats, edges, buckets, signs)


def train(minutes: float, lib: Library, threads=4, batch=2000, log=print, seed=7):
    tree = build(BUCKETS)
    regret = np.zeros((tree.n_info, MAXA))
    ssum = np.zeros((tree.n_info, MAXA))
    args = (tree.kind, tree.player, tree.street, tree.nact, tree.child, tree.t0, tree.t1,
            tree.folder, tree.info_base, regret, ssum)
    t_end = time.time() + minutes * 60
    it = 1
    history = []
    start = time.time()
    while time.time() < t_end:
        run_batch(threads, batch, it, seed + it, lib.buckets, lib.signs, *args)
        it += threads * batch
        history.append((it, time.time() - start))
        if len(history) % 20 == 0:
            log(f"{it:,} iterations, {time.time() - start:.0f}s")
    return tree, regret, ssum, it, history


def average_policy(tree, ssum):
    pol = np.zeros_like(ssum, dtype=np.float32)
    for node in np.where(tree.kind == DECISION)[0]:
        b0 = tree.info_base[node]
        nb = BUCKETS[tree.street[node]]
        na = tree.nact[node]
        block = ssum[b0:b0 + nb, :na]
        tot = block.sum(1, keepdims=True)
        pol[b0:b0 + nb, :na] = np.where(tot > 0, block / np.where(tot > 0, tot, 1), 1.0 / na)
    return pol


def save(path, tree, pol, lib, iters, history):
    np.savez_compressed(path, policy=pol.astype(np.float16), edges=lib.edges,
                        iterations=iters, history=np.array(history),
                        buckets=np.array(BUCKETS), n_info=tree.n_info)


def load(path=DATA / "hunl_policy.npz"):
    z = np.load(path)
    tree = build(tuple(int(x) for x in z["buckets"]))
    assert tree.n_info == int(z["n_info"]), "tree changed since the policy was trained"
    return tree, z["policy"].astype(np.float32), z["edges"], int(z["iterations"])
