import sys
sys.path.insert(0, '/home/claude/poker-lab')
import numpy as np
from pokerlab.engine import play_hand
from pokerlab.cards import card_str
from pokerlab.lab.sandbox import load_bot_class
from pokerlab.lab.baselines import make_baseline
from pokerlab.lab.variants import ANTE_UP
B = load_bot_class(sys.argv[1]); opp = sys.argv[2]; n = int(sys.argv[3]); thr = float(sys.argv[4])
me = B(); o = make_baseline(opp, 7)
rng = np.random.default_rng(11)
for i in range(n):
    deck = rng.permutation(52)[:9]
    seat = i % 2
    ag = [me, o] if seat == 0 else [o, me]
    r = play_hand(ag, deck, hand_id=i, rules=ANTE_UP, record_notes=False)
    if abs(r.payoff[seat]) >= thr * 100:
        acts = ' '.join(('ME' if a['seat'] == seat else 'op') + ':' + a['kind'][0] + (str(a['amount']) if a['kind'] in ('bet','raise','call') else '')
                        if 'seat' in a and a['kind'] not in ('post',) else ('|' if a['kind'] == 'deal' else '') for a in r.actions)
        print(i, 'SB' if seat == 0 else 'BB', [card_str(c) for c in r.holes[seat]], [card_str(c) for c in r.holes[1-seat]], [card_str(c) for c in r.board], r.payoff[seat] // 100, acts)
