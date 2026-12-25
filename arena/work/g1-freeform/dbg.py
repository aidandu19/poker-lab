import sys
sys.path.insert(0, '/home/claude/poker-lab')
import numpy as np
from pokerlab.engine import play_hand
from pokerlab.lab.sandbox import load_bot_class
from pokerlab.lab.baselines import make_baseline
from pokerlab.lab.variants import ANTE_UP
B = load_bot_class(sys.argv[1]); opp = sys.argv[2]; target = set(int(x) for x in sys.argv[3].split(','))
me = B(); o = make_baseline(opp, 7)
orig = me.act
def act(v):
    a = orig(v)
    if v.hand_id in target:
        print(v.hand_id, v.street, v.hole, v.board, 'pot', v.pot, 'tc', v.to_call, [(round(e), x) for e, x in me.last])
    return a
me.act = act
rng = np.random.default_rng(11)
for i in range(max(target) + 1):
    deck = rng.permutation(52)[:9]
    seat = i % 2
    ag = [me, o] if seat == 0 else [o, me]
    play_hand(ag, deck, hand_id=i, rules=ANTE_UP, record_notes=False)
print({k: me.getT(k) for k in me.S if k[0] == 'pf' or k in ('sbf', 'bbl')})
