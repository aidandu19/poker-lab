import sys
sys.path.insert(0, '/home/claude/poker-lab')
import numpy as np
from pokerlab.engine import play_hand
from pokerlab.lab.sandbox import load_bot_class
from pokerlab.lab.baselines import make_baseline
from pokerlab.lab.variants import ANTE_UP
B = load_bot_class(sys.argv[1]); opp = sys.argv[2]; target = int(sys.argv[3]); street=int(sys.argv[4])
me = B(); o = make_baseline(opp, 7)
orig = me.act
def act(v):
    if v.hand_id == target and v.street == street and v.to_call >= int(sys.argv[5]):
        a = orig(v)
        print('pis', me.pis(), 'beta', me.beta(), 'lh ln', me.lh, me.ln)
        for (pre,b,bp) in me.snaps: print(' snap bp', bp, 'k', )
        u, dh, dn = me.items(v.street)
        ph, pn = me.pis()
        for key in [("pf",3,1), ("pf",2,1), ("pf",3,0)]:
            print(key, me.getT(key), me.base(key), me.S.get(key, [0,0,0,0])[1:])
        print('last', [(round(e), x) for e, x in me.last], me.dbg)
        return a
    return orig(v)
me.act = act
rng = np.random.default_rng(11)
for i in range(target + 1):
    deck = rng.permutation(52)[:9]
    seat = i % 2
    ag = [me, o] if seat == 0 else [o, me]
    play_hand(ag, deck, hand_id=i, rules=ANTE_UP, record_notes=False)
