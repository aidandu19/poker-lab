"""Estimate bucket transition matrices flop->turn->river from random deals."""
import numpy as np, sys
sys.path.insert(0, '.')
from cdf_table import CDF
from pokerlab.cards import equity_vs_random, river_strength
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 10
rng = np.random.default_rng(7)
def pct(st, eq):
    q = np.array(CDF[st]); return float(np.interp(eq, q, np.linspace(0, 1, len(q))))
Tf = np.zeros((NB, NB)); Tt = np.zeros((NB, NB))
for _ in range(15000):
    d = rng.permutation(52); h0, h1 = int(d[0]), int(d[1])
    b = np.array(d[2:7], dtype=np.int64)
    f = pct(1, equity_vs_random(h0, h1, b[:3], 150))
    t = pct(2, equity_vs_random(h0, h1, b[:4], 150))
    r = river_strength(h0, h1, b)
    bf, bt, br = (min(NB - 1, int(x * NB)) for x in (f, t, r))
    Tf[bf, bt] += 1; Tt[bt, br] += 1
Tf /= Tf.sum(1, keepdims=True); Tt /= Tt.sum(1, keepdims=True)
np.savez("trans.npz", Tf=Tf, Tt=Tt)
np.set_printoptions(precision=2, suppress=True); print(Tf); print(Tt)
