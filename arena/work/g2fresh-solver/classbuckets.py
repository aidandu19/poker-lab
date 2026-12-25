"""Offline: P(bucket on street s | preflop class), 169 x 16 per street."""
import json
import numpy as np
from numba import njit
from pokerlab.cards import equity_vs_random, river_strength, class_combos

WD = '/home/claude/poker-lab/arena/work/g2fresh-solver/'
B = json.load(open(WD + 'buckets.json'))
N = 16
PER = 300


@njit(cache=True)
def feats(c0, c1, per, seed):
    np.random.seed(seed)
    out = np.zeros((per, 3))
    deck = np.empty(50, np.int64)
    m = 0
    for c in range(52):
        if c != c0 and c != c1:
            deck[m] = c; m += 1
    for d in range(per):
        for k in range(5):
            r = k + np.random.randint(50 - k)
            t = deck[k]; deck[k] = deck[r]; deck[r] = t
        b = deck[:5].copy()
        out[d, 0] = equity_vs_random(c0, c1, b[:3].copy(), 200)
        out[d, 1] = equity_vs_random(c0, c1, b[:4].copy(), 200)
        out[d, 2] = river_strength(c0, c1, b)
    return out


C = np.zeros((3, 169, N))
for k in range(169):
    combos = class_combos(k)
    c0, c1 = combos[0]
    f = feats(c0, c1, PER, 1000 + k)
    for s in range(3):
        q = np.array(B[str(s + 1)]['q'])
        p = np.interp(f[:, s], q, np.linspace(0, 1, len(q)))
        b = np.minimum((p * N).astype(int), N - 1)
        C[s, k] = np.bincount(b, minlength=N) / PER
json.dump({'C': np.round(C, 4).tolist()}, open(WD + 'classbuckets.json', 'w'))
print('AA flop', np.round(C[0, 0], 2)); print('72o flop', np.round(C[0, 168], 2))
