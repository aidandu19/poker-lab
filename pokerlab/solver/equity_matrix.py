"""169 x 169 preflop all-in equity matrix with card-removal weights.

E[i, j] = equity of hand class i against class j, averaged over every
disjoint pair of combos (sampled boards per pair). W[i, j] = number of
disjoint combo pairs, which is how much class j shows up opposite i.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from numba import njit, prange

from ..cards import class_combos, eval_hand

CACHE = Path(__file__).resolve().parents[2] / "data" / "preflop_equity.npz"


@njit(parallel=True, cache=True)
def _fill(combos, starts, boards_per_pair, seed):
    n = 169
    E = np.zeros((n, n))
    W = np.zeros((n, n))
    for i in prange(n):
        np.random.seed(seed + i)
        deck = np.empty(52, np.int64)
        board = np.empty(5, np.int64)
        for j in range(n):
            if j < i:
                continue
            tot = 0.0
            cnt = 0.0
            for a in range(starts[i], starts[i + 1]):
                a0, a1 = combos[a, 0], combos[a, 1]
                for b in range(starts[j], starts[j + 1]):
                    b0, b1 = combos[b, 0], combos[b, 1]
                    if a0 == b0 or a0 == b1 or a1 == b0 or a1 == b1:
                        continue
                    m = 0
                    for c in range(52):
                        if c != a0 and c != a1 and c != b0 and c != b1:
                            deck[m] = c
                            m += 1
                    for _ in range(boards_per_pair):
                        for k in range(5):
                            r = k + np.random.randint(m - k)
                            t = deck[k]
                            deck[k] = deck[r]
                            deck[r] = t
                            board[k] = deck[k]
                        s0 = eval_hand(a0, a1, board)
                        s1 = eval_hand(b0, b1, board)
                        if s0 > s1:
                            tot += 1.0
                        elif s0 == s1:
                            tot += 0.5
                    cnt += 1.0
            W[i, j] = cnt
            W[j, i] = cnt
            if cnt > 0:
                E[i, j] = tot / (cnt * boards_per_pair)
                E[j, i] = 1.0 - E[i, j]
    return E, W


def compute(boards_per_pair: int = 400, seed: int = 11):
    combos, starts = [], [0]
    for k in range(169):
        cs = class_combos(k)
        combos.extend(cs)
        starts.append(len(combos))
    E, W = _fill(np.array(combos, np.int64), np.array(starts, np.int64), boards_per_pair, seed)
    np.fill_diagonal(E, 0.5)
    return E, W


def load():
    if CACHE.exists():
        z = np.load(CACHE)
        return z["E"], z["W"]
    E, W = compute()
    CACHE.parent.mkdir(exist_ok=True)
    np.savez_compressed(CACHE, E=E.astype(np.float32), W=W.astype(np.float32))
    return E, W
