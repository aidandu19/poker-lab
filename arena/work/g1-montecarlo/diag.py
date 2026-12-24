import sys, collections
sys.path.insert(0, "/home/claude/poker-lab")
import importlib.util
from pokerlab.lab.sandbox import make_factory, two_table_duplicate
from pokerlab.lab.variants import ANTE_UP
from pokerlab.lab.baselines import make_baseline
from pokerlab.engine import play_hand
import numpy as np
spec = importlib.util.spec_from_file_location("b", sys.argv[1]); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
opp = sys.argv[2]; n = int(sys.argv[3])
C = collections.Counter()
class Wrap:
    def __init__(s): s.b = mod.Bot(); s.name="me"
    def act(s, v):
        a = s.b.act(v)
        sit = ("pre" if v.street==0 else "post%d"%v.street, "SB" if v.seat==0 else "BB",
               "face" if v.to_call>0 else "free", len([h for h in v.history if h[0]==v.street]))
        if v.street==0: sit = sit + (int(v.to_call),)
        C[sit + (a.kind,)] += 1
        return a
    def hand_over(s, r, seat): s.b.hand_over(r, seat)
rng = np.random.default_rng(5)
me1, me2 = Wrap(), Wrap(); o1, o2 = make_baseline(opp, 3), make_baseline(opp, 4)
tot = 0
for i in range(n):
    d = rng.permutation(52)[:9]
    r1 = play_hand([me1, o1], d, hand_id=2*i, rules=ANTE_UP, record_notes=False)
    me1.hand_over(r1, 0)
    r2 = play_hand([o2, me2], d, hand_id=2*i+1, rules=ANTE_UP, record_notes=False)
    me2.hand_over(r2, 1)
    tot += r1.payoff[0] + r2.payoff[1]
print("bb/100", tot/100/(2*n)*100)
for k in sorted(C, key=str): 
    if k[0]=="pre" or C[k]>=5: print(k, C[k])
print("u", me1.b.uu, "m", me1.b.m, "b", me1.b.b, "br", me1.b.br, {k: [round(x) for x in v] for k,v in me1.b.stats.items()})
