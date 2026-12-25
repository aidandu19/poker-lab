import copy
import sys, collections
sys.path.insert(0, '/home/claude/poker-lab')
import numpy as np
from pokerlab.lab.sandbox import load_bot_class
from pokerlab.lab.baselines import make_baseline
from pokerlab.lab.variants import VARIANTS
from pokerlab.engine import play_hand
B = load_bot_class(sys.argv[1]); o = sys.argv[2]; n = int(sys.argv[3])
rng = np.random.default_rng(int(sys.argv[4]) if len(sys.argv) > 4 else 99)
agg = collections.defaultdict(lambda: [0, 0.0])
me, opp = B(), make_baseline(o, seed=5); me2, opp2 = B(), make_baseline(o, seed=6)
tot = 0
for i in range(n):
    deck = rng.permutation(52)[:9]
    for ms, (m, op) in enumerate([(me, opp), (me2, opp2)]):
        seats = [m, op] if ms == 0 else [op, m]
        r = play_hand(seats, deck, hand_id=i, rules=VARIANTS['ante-up'], record_notes=False)
        import copy
        rr = copy.copy(r)
        if not r.showdown:
            hl = list(r.holes); hl[1 - ms] = None; rr.holes = tuple(hl)
        m.hand_over(rr, ms)
        if hasattr(op, 'hand_over'): op.hand_over(r, 1 - ms)
        p = r.payoff[ms] / 100; tot += p
        acts = [a for a in r.actions if 'seat' in a and a['kind'] != 'post']
        last = max((a['street'] for a in acts), default=0)
        how = 'sd' if r.showdown else ('Ifold' if acts[-1]['seat'] == ms else 'Ofold')
        k = (ms, last, how); agg[k][0] += 1; agg[k][1] += p
print('bb/100 per hand', tot / (2 * n) * 100)
for k in sorted(agg): print(k, agg[k][0], round(agg[k][1], 1))
print('lam', me.lam(), me.sd) if hasattr(me,'lam') else None
