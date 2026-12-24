import sys, collections
sys.path.insert(0, '/home/claude/poker-lab')
import numpy as np
from pokerlab.engine import play_hand
from pokerlab.lab.sandbox import load_bot_class
from pokerlab.lab.baselines import make_baseline
from pokerlab.lab.variants import ANTE_UP
B = load_bot_class(sys.argv[1]); opp = sys.argv[2]; n = int(sys.argv[3])
me = B(); o = make_baseline(opp, 7)
rng = np.random.default_rng(5)
cnt = collections.Counter(); tot = 0
for i in range(n):
    deck = rng.permutation(52)[:9]
    seat = i % 2
    ag = [me, o] if seat == 0 else [o, me]
    r = play_hand(ag, deck, hand_id=i, rules=ANTE_UP, record_notes=False)
    tot += r.payoff[seat]
    for a in r.actions:
        if a.get('seat') == seat:
            k = a['kind']
            if k in ('bet', 'raise'):
                k += str(min(a['amount'] // 100, 9)) if a['street'] == 0 else ''
            cnt[(a['street'], 'SB' if seat == 0 else 'BB', k)] += 1
for k in sorted(cnt): print(k, cnt[k])
print('bb/100', tot / n)
print({k: [round(x,3) for x in me.getT(k)] for k in me.S}, me.beta())
