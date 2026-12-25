import sys, numpy as np
sys.path.insert(0, '/home/claude/poker-lab')
import importlib.util
spec = importlib.util.spec_from_file_location('b', sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
from pokerlab.lab.baselines import make_baseline
from pokerlab.engine import play_hand
from pokerlab.lab.variants import ANTE_UP as R
orig = m.MCBot.blend
rec = []
def blend(self, p, w):
    r = orig(self, p, w); 
    if self.u > 0.9: rec.append(float((r * w).sum() / w.sum()))
    return r
m.MCBot.blend = blend
a = m.Bot(); b = make_baseline('random', 3); rng = np.random.default_rng(3)
for i in range(300):
    play_hand([a, b] if i % 2 == 0 else [b, a], rng.permutation(52)[:9], hand_id=i, rules=R)
rec = np.array(rec); print(len(rec)); print(np.round(np.percentile(rec, [10, 25, 50, 75, 90]), 3))
