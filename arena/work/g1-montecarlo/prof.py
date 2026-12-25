import sys, cProfile, pstats, importlib.util
sys.path.insert(0, "/home/claude/poker-lab")
spec = importlib.util.spec_from_file_location("b", sys.argv[1]); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
from pokerlab.lab.baselines import make_baseline
from pokerlab.engine import play_hand
from pokerlab.lab.variants import ANTE_UP
import numpy as np
rng = np.random.default_rng(5)
me, o = mod.Bot(), make_baseline(sys.argv[2], 3)
def run():
    for i in range(150):
        d = rng.permutation(52)[:9]
        r = play_hand([me, o] if i%2==0 else [o, me], d, hand_id=i, rules=ANTE_UP, record_notes=False)
        me.hand_over(r, i%2)
cProfile.run("run()", "p.out")
pstats.Stats("p.out").sort_stats("tottime").print_stats(14)
