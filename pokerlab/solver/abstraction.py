"""Card abstraction: map a hand + board to a bucket on each street.

Preflop is lossless (169 classes). Postflop uses EHS^2 percentile
buckets: flop and turn by expected hand strength squared over sampled
runouts, river by exact hand strength. Percentile edges are fitted on a
large sample of random deals, so every bucket holds about the same
share of hands.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

from ..cards import ehs2, eval_hand, river_strength

# class index lookup for numba: [52, 52] -> 0..168
_CLS = np.zeros((52, 52), np.int64)
for _a in range(52):
    for _b in range(52):
        if _a == _b:
            continue
        r0, r1 = _a >> 2, _b >> 2
        hi, lo = max(r0, r1), min(r0, r1)
        row, col = 12 - hi, 12 - lo
        if r0 == r1 or (_a & 3) == (_b & 3):
            _CLS[_a, _b] = row * 13 + col
        else:
            _CLS[_a, _b] = col * 13 + row
CLASS_LUT = _CLS

RUNOUTS, OPPS = 24, 40


@njit(cache=True)
def street_feature(h0, h1, board, street):
    if street == 1:
        return ehs2(h0, h1, board[:3], RUNOUTS, OPPS)
    if street == 2:
        return ehs2(h0, h1, board[:4], RUNOUTS, OPPS)
    return river_strength(h0, h1, board[:5])


@njit(parallel=True, cache=True)
def deal_features(n, seed):
    """Random deals and both players' features on flop, turn, river.

    Returns cards [n, 9] and feats [n, 2, 3]."""
    cards = np.empty((n, 9), np.int64)
    feats = np.empty((n, 2, 3))
    for i in prange(n):
        np.random.seed(seed + i)
        deck = np.arange(52)
        for k in range(9):
            r = k + np.random.randint(52 - k)
            t = deck[k]
            deck[k] = deck[r]
            deck[r] = t
            cards[i, k] = deck[k]
        board = cards[i, 4:9]
        for p in range(2):
            for s in range(1, 4):
                feats[i, p, s - 1] = street_feature(cards[i, 2 * p], cards[i, 2 * p + 1], board, s)
    return cards, feats


@njit(cache=True)
def _bucket(x, edges):
    lo, hi = 0, len(edges)
    while lo < hi:
        m = (lo + hi) // 2
        if edges[m] <= x:
            lo = m + 1
        else:
            hi = m
    return lo


@njit(parallel=True, cache=True)
def bucketize(cards, feats, edges, lut):
    n = cards.shape[0]
    out = np.empty((n, 2, 4), np.int64)
    for i in prange(n):
        for p in range(2):
            out[i, p, 0] = lut[cards[i, 2 * p], cards[i, 2 * p + 1]]
            for s in range(3):
                out[i, p, s + 1] = _bucket(feats[i, p, s], edges[s])
    return out


@njit(parallel=True, cache=True)
def showdown_signs(cards):
    """+1 if seat 0 wins at showdown, -1 if seat 1 wins, 0 on a tie."""
    n = cards.shape[0]
    out = np.empty(n, np.int64)
    for i in prange(n):
        b = cards[i, 4:9]
        s0 = eval_hand(cards[i, 0], cards[i, 1], b)
        s1 = eval_hand(cards[i, 2], cards[i, 3], b)
        out[i] = 1 if s0 > s1 else (-1 if s1 > s0 else 0)
    return out


def fit_edges(feats, n_buckets):
    """Percentile edges per street (n_buckets - 1 inner cut points)."""
    qs = np.linspace(0, 1, n_buckets + 1)[1:-1]
    edges = np.zeros((3, n_buckets - 1))
    for s in range(3):
        x = feats[:, :, s].ravel()
        edges[s] = np.quantile(x, qs)
    return edges


def bucket_for(hole, board, edges) -> int:
    """Bucket of one hand at play time."""
    h0, h1 = int(hole[0]), int(hole[1])
    if len(board) == 0:
        return int(CLASS_LUT[h0, h1])
    street = {3: 1, 4: 2, 5: 3}[len(board)]
    b = np.zeros(5, np.int64)
    b[:len(board)] = board
    x = street_feature(h0, h1, b, street)
    return int(_bucket(x, edges[street - 1])), float(x)
