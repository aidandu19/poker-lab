import sys, collections
sys.path.insert(0, "/home/claude/poker-lab")
import importlib.util
from pokerlab.lab.baselines import make_baseline
from pokerlab.engine import play_hand
from pokerlab.lab.variants import ANTE_UP
from pokerlab.cards import class_name
import numpy as np
spec = importlib.util.spec_from_file_location("b", sys.argv[1]); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
opp = sys.argv[2]; n = int(sys.argv[3])
class W(mod.Bot):
    def act(self, v):
        a = super().act(v)
        nr = sum(1 for h in v.history if h[2]=="raise")
        if v.street == 0 and nr >= 2:
            w = self.w; e = mod.EQ[self.myclass, mod.CLS]
            print(class_name(self.myclass), "seat", v.seat, "nr", nr, "tocall", v.to_call, "pot", v.pot, "eq", round((w*e).sum()/w.sum(),3), "xtop", round(self.xtop,3), "->", a, "stacks", v.stacks)
        return a
rng = np.random.default_rng(5)
me1, me2 = W(), W(); o1, o2 = make_baseline(opp, 3), make_baseline(opp, 4)
for i in range(n):
    d = rng.permutation(52)[:9]
    r1 = play_hand([me1, o1], d, hand_id=2*i, rules=ANTE_UP, record_notes=False); me1.hand_over(r1, 0)
    r2 = play_hand([o2, me2], d, hand_id=2*i+1, rules=ANTE_UP, record_notes=False); me2.hand_over(r2, 1)
print(me2.stats)
