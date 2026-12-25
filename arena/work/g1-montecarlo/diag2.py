import sys, collections
sys.path.insert(0, "/home/claude/poker-lab")
import importlib.util
from pokerlab.lab.baselines import make_baseline
from pokerlab.engine import play_hand
from pokerlab.lab.variants import ANTE_UP
import numpy as np
spec = importlib.util.spec_from_file_location("b", sys.argv[1]); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
opp = sys.argv[2]; n = int(sys.argv[3])
rng = np.random.default_rng(int(sys.argv[4]) if len(sys.argv)>4 else 5)
me1, me2 = mod.Bot(), mod.Bot(); o1, o2 = make_baseline(opp, 3), make_baseline(opp, 4)
G = collections.defaultdict(lambda: [0, 0.0])
def line(rec, seat):
    pre = "".join(("M" if a["seat"]==seat else "o") + a["kind"][0] for a in rec.actions if a.get("seat") is not None and a["street"]==0 and a["kind"]!="post")
    last = max(a["street"] for a in rec.actions)
    return (("SB" if seat==0 else "BB"), pre, "st%d"%last, "sd" if rec.showdown else "")
for i in range(n):
    d = rng.permutation(52)[:9]
    r1 = play_hand([me1, o1], d, hand_id=2*i, rules=ANTE_UP, record_notes=False); me1.hand_over(r1, 0)
    r2 = play_hand([o2, me2], d, hand_id=2*i+1, rules=ANTE_UP, record_notes=False); me2.hand_over(r2, 1)
    for r, s in ((r1,0),(r2,1)):
        k = line(r, s); G[k][0]+=1; G[k][1]+=r.payoff[s]/100
tot = sum(v[1] for v in G.values())
print("bb/100", tot/(2*n)*100)
for k, v in sorted(G.items(), key=lambda kv: kv[1][1]):
    if v[0] >= 8: print(k, v[0], round(v[1],1), round(v[1]/v[0],2))
