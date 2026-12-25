import sys, collections
sys.path.insert(0, '/home/claude/poker-lab')
import numpy as np
from pokerlab.lab.sandbox import load_bot_class
from pokerlab.lab.baselines import make_baseline
from pokerlab.lab.variants import VARIANTS
from pokerlab.engine import play_hand
from pokerlab.cards import card_str
B = load_bot_class(sys.argv[1]); o = sys.argv[2]; n = int(sys.argv[3])
me, opp = B(), make_baseline(o, seed=5)
rng = np.random.default_rng(99); tot = 0
for i in range(n):
    deck = rng.permutation(52)[:9]
    seats = [me, opp] if i % 2 == 0 else [opp, me]
    r = play_hand(seats, deck, hand_id=i, rules=VARIANTS['ante-up'], record_notes=False)
    ms = 0 if i % 2 == 0 else 1
    me.hand_over(r, ms); opp.hand_over(r, 1 - ms)
    tot += r.payoff[ms]
    if i < int(sys.argv[4]):
        print(ms, [card_str(c) for c in r.holes[ms]], [card_str(c) for c in r.holes[1-ms]], [card_str(c) for c in r.board],
              [(a['seat'], a['kind'][:2], a['amount']) for a in r.actions if 'seat' in a and a['kind'] != 'post'], r.payoff[ms])
print(tot / n)
print(me.cnt)
