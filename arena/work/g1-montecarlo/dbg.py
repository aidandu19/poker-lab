import sys
sys.path.insert(0, "/home/claude/poker-lab")
import importlib.util
from pokerlab.lab.baselines import make_baseline
from pokerlab.engine import play_hand, View, Action
from pokerlab.lab.variants import ANTE_UP
from pokerlab.cards import parse_cards
import numpy as np
spec = importlib.util.spec_from_file_location("b", sys.argv[1]); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
opp = sys.argv[2]
rng = np.random.default_rng(5)
me, o = mod.Bot(), make_baseline(opp, 3)
for i in range(300):
    d = rng.permutation(52)[:9]
    r = play_hand([me, o], d, hand_id=i, rules=ANTE_UP, record_notes=False); me.hand_over(r, 0)
print(me.stats)
orig = me.ev_raise
def evr(*a, **k):
    v = orig(*a, **k); print("  raise inv", a[6], "EV", round(v,1)); return v
origp = me.ev_passive
def evp(*a, **k):
    v = origp(*a, **k); print("  passive EV", round(v,1)); return v
me.ev_raise = evr; me.ev_passive = evp
for h in ["7c2d", "Qc8d", "AsKd", "5c5d"]:
    v = View(seat=0, hole=tuple(parse_cards(h)), board=(), street=0, pot=250, to_call=50, committed=(50,100), stacks=(2900,2850), min_raise_to=200, max_raise_to=400, history=[], hand_id=10**6+len(h)+ord(h[0]), rules=ANTE_UP)
    print(h, me.act(v))
