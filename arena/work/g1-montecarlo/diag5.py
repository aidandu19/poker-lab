import sys, collections
sys.path.insert(0, "/home/claude/poker-lab")
import importlib.util
from pokerlab.lab.baselines import make_baseline
from pokerlab.engine import play_hand
from pokerlab.lab.variants import ANTE_UP
import numpy as np
spec = importlib.util.spec_from_file_location("b", sys.argv[1]); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
opp = sys.argv[2]; n = int(sys.argv[3])
R = collections.defaultdict(lambda: [0,0.0,0.0,0.0,0.0])
class W(mod.Bot):
    def observe(self, street, board, kind, pot, to_call, raises, aggr, amount, mycom):
        if street>0 and to_call>0 and street in self.cache:
            s,e,live = self.cache[street]; w=self.w*live; tot=w.sum()
            po = to_call/(pot+to_call)
            pf,pc,pr = self.post_resp(s, aggr, po)
            k=(street, "big" if po>0.3 else "small")
            r=R[k]; r[0]+=1; r[1]+=(w*pf).sum()/tot; r[2]+= kind=="fold"; r[3]+=(w*pr).sum()/tot; r[4]+= kind=="raise"
        return super().observe(street, board, kind, pot, to_call, raises, aggr, amount, mycom)
rng = np.random.default_rng(5)
me1, me2 = W(), W(); o1, o2 = make_baseline(opp, 3), make_baseline(opp, 4)
for i in range(n):
    d = rng.permutation(52)[:9]
    r1 = play_hand([me1, o1], d, hand_id=2*i, rules=ANTE_UP, record_notes=False); me1.hand_over(r1, 0)
    r2 = play_hand([o2, me2], d, hand_id=2*i+1, rules=ANTE_UP, record_notes=False); me2.hand_over(r2, 1)
for k in sorted(R): r=R[k]; print(opp, k, r[0], "predfold %.2f actual %.2f | predraise %.2f actual %.2f" % (r[1]/r[0], r[2]/r[0], r[3]/r[0], r[4]/r[0]))
