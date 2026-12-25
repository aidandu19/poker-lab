import sys, collections, copy
sys.path.insert(0, '/home/claude/poker-lab')
import numpy as np
from pokerlab.lab.sandbox import load_bot_class
from pokerlab.lab.baselines import make_baseline
from pokerlab.lab.variants import VARIANTS
from pokerlab.engine import play_hand
B = load_bot_class(sys.argv[1]); o = sys.argv[2]; n = int(sys.argv[3])
rng = np.random.default_rng(int(sys.argv[4]))
agg = collections.defaultdict(lambda: [0, 0.0])
me, opp = B(), make_baseline(o, seed=5); me2, opp2 = B(), make_baseline(o, seed=6)
tot=0
for i in range(n):
    deck = rng.permutation(52)[:9]
    for ms, (m, op) in enumerate([(me, opp), (me2, opp2)]):
        seats = [m, op] if ms == 0 else [op, m]
        r = play_hand(seats, deck, hand_id=i, rules=VARIANTS['ante-up'], record_notes=False)
        rr = copy.copy(r)
        if not r.showdown:
            hl = list(r.holes); hl[1 - ms] = None; rr.holes = tuple(hl)
        m.hand_over(rr, ms)
        if hasattr(op, 'hand_over'): op.hand_over(r, 1 - ms)
        tot += r.payoff[ms]/100
        for st in (1, 2, 3):
            line = ''.join(('M' if a['seat'] == ms else 'o') + a['kind'][:2] for a in r.actions if 'seat' in a and a['street'] == st)
            if line:
                k = (st, line); agg[k][0] += 1; agg[k][1] += r.payoff[ms] / 100
print(tot/2/n*100)
for k in sorted(agg, key=lambda k: agg[k][1])[:14]: print(k, agg[k][0], round(agg[k][1], 1), round(agg[k][1]/agg[k][0], 2))
print(me.mine, me2.mine, me.lam())
