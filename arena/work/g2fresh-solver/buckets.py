"""Offline: per street, CDF of equity-vs-random (200 samples, the bot's runtime feature) and
the bucket-vs-bucket showdown win matrix that the postflop toy game uses."""
import sys, json, time
import numpy as np
from numba import njit
from pokerlab.cards import equity_vs_random, eval_hand, river_strength

N = 16
DEALS = int(sys.argv[1]) if len(sys.argv) > 1 else 60000
SAMP = 200


@njit(cache=True)
def sample(street, deals, seed, samp):
    np.random.seed(seed)
    nb = 3 if street == 1 else (4 if street == 2 else 5)
    feats = np.zeros((deals, 2))
    res = np.zeros(deals)
    deck = np.arange(52)
    for d in range(deals):
        for k in range(9):
            r = k + np.random.randint(52 - k)
            t = deck[k]; deck[k] = deck[r]; deck[r] = t
        b = deck[4:9].copy()
        bs = b[:nb].copy()
        if street == 3:
            feats[d, 0] = river_strength(deck[0], deck[1], bs)
            feats[d, 1] = river_strength(deck[2], deck[3], bs)
        else:
            feats[d, 0] = equity_vs_random(deck[0], deck[1], bs, samp)
            feats[d, 1] = equity_vs_random(deck[2], deck[3], bs, samp)
        s0 = eval_hand(deck[0], deck[1], b)
        s1 = eval_hand(deck[2], deck[3], b)
        res[d] = 1.0 if s0 > s1 else (0.5 if s0 == s1 else 0.0)
    return feats, res


out = {}
for st in (1, 2, 3):
    t = time.time()
    f, r = sample(st, DEALS, 7 + st, SAMP)
    allf = np.concatenate([f[:, 0], f[:, 1]])
    qs = np.quantile(allf, np.linspace(0, 1, 101))
    pct = lambda x: np.interp(x, qs, np.linspace(0, 1, 101))
    b0 = np.minimum((pct(f[:, 0]) * N).astype(int), N - 1)
    b1 = np.minimum((pct(f[:, 1]) * N).astype(int), N - 1)
    M = np.zeros((N, N)); C = np.zeros((N, N))
    np.add.at(M, (b0, b1), r); np.add.at(C, (b0, b1), 1)
    np.add.at(M, (b1, b0), 1 - r); np.add.at(C, (b1, b0), 1)
    M = M / np.maximum(C, 1)
    M = 0.5 * (M + 1 - M.T)
    out[st] = {'q': np.round(qs, 4).tolist(), 'M': np.round(M, 4).tolist()}
    print(st, time.time() - t, 'diag', np.round(np.diag(M), 2)[:5], 'row0', np.round(M[0], 2), 'top', np.round(M[-1], 2))
json.dump(out, open('/home/claude/poker-lab/arena/work/g2fresh-solver/buckets.json', 'w'))
