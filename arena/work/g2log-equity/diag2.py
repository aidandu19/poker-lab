import sys, numpy as np
sys.path.insert(0, '/home/claude/poker-lab')
from pokerlab.lab.sandbox import load_bot_class
from pokerlab.lab.baselines import make_baseline
from pokerlab.engine import play_hand, BB
from pokerlab.lab.score import derive_seed
from pokerlab.lab.variants import ANTE_UP as R
from pokerlab.cards import card_str
path, opp, pairs, pat = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
cls = load_bot_class(path); a1, a2 = cls(), cls(); b1, b2 = make_baseline(opp, 3), make_baseline(opp, 4)
rng = np.random.default_rng(derive_seed(7, opp))
for i in range(pairs):
    deck = rng.permutation(52)[:9]
    r1 = play_hand([a1, b1], deck, hand_id=2*i, rules=R)
    r2 = play_hand([b2, a2], deck, hand_id=2*i+1, rules=R)
    for r, me in ((r1, 0), (r2, 1)):
        pre = ''.join(('M' if a['seat'] == me else 'o') + a['kind'][0] for a in r.actions if a.get('street') == 0 and a['kind'] in ('fold','call','check','raise','bet'))
        if pre.startswith(pat):
            print(me, [card_str(c) for c in r.holes[me]], [card_str(c) for c in r.holes[1-me]], r.payoff[me]/BB,
                  [(x['seat'] == me and 'M' or 'o', x['kind'], x['amount']) for x in r.actions if x.get('street') == 0 and 'seat' in x][2:])
