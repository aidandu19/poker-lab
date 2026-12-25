import sys, numpy as np
sys.path.insert(0, '/home/claude/poker-lab')
from pokerlab.lab.sandbox import load_bot_class
from pokerlab.lab.baselines import make_baseline
from pokerlab.engine import play_hand
from pokerlab.lab.score import derive_seed
from pokerlab.lab.variants import ANTE_UP as R
cls = load_bot_class(sys.argv[1]); opp = sys.argv[2]
a = cls(); b = make_baseline(opp, 3)
rng = np.random.default_rng(derive_seed(9, opp)); out = []; nmc = 0
for i in range(600):
    deck = rng.permutation(52)[:9]
    play_hand([a, b] if i % 2 == 0 else [b, a], deck, hand_id=i, rules=R)
    nmc += a.cur is a.m
    if i in (25, 50, 100, 200, 599): out.append(round(a.m.u, 2))
print(opp, out, 'mc hands', nmc)
