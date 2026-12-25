"""Offline: bucket transition matrices flop->turn and turn->river for one hand."""
import json, sys
import numpy as np
from numba import njit
from pokerlab.cards import equity_vs_random, river_strength

N = 16
B = json.load(open('/home/claude/poker-lab/arena/work/g2fresh-solver/buckets.json'))
DEALS = int(sys.argv[1]) if len(sys.argv) > 1 else 50000


@njit(cache=True)
def sample(deals, seed):
    np.random.seed(seed)
    f = np.zeros((deals, 3))
    deck = np.arange(52)
    for d in range(deals):
        for k in range(7):
            r = k + np.random.randint(52 - k)
            t = deck[k]; deck[k] = deck[r]; deck[r] = t
        b = deck[2:7].copy()
        f[d, 0] = equity_vs_random(deck[0], deck[1], b[:3].copy(), 200)
        f[d, 1] = equity_vs_random(deck[0], deck[1], b[:4].copy(), 200)
        f[d, 2] = river_strength(deck[0], deck[1], b)
    return f


f = sample(DEALS, 99)
bk = []
for s in range(3):
    q = np.array(B[str(s + 1)]['q'])
    p = np.interp(f[:, s], q, np.linspace(0, 1, len(q)))
    bk.append(np.minimum((p * N).astype(int), N - 1))
out = {}
for a, name in ((0, 'ft'), (1, 'tr')):
    T = np.zeros((N, N))
    np.add.at(T, (bk[a], bk[a + 1]), 1)
    T = (T + 0.5) / (T + 0.5).sum(1, keepdims=True)
    out[name] = np.round(T, 4).tolist()
    print(name, np.round(T[0], 2), np.round(T[8], 2), np.round(T[15], 2), sep='\n')
json.dump(out, open('/home/claude/poker-lab/arena/work/g2fresh-solver/trans.json', 'w'))
