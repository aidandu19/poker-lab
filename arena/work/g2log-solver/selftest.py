import sys, importlib.util, time, numpy as np
sys.path.insert(0, '/home/claude/poker-lab')
from pokerlab.lab.sandbox import two_table_duplicate
from pokerlab.lab.baselines import make_baseline
from pokerlab.lab.variants import ANTE_UP
spec = importlib.util.spec_from_file_location("b", sys.argv[1]); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
pairs = int(sys.argv[2]); opps = sys.argv[3].split(',')
bots = []
for o in opps:
    t = time.time()
    holder = []
    def mk(i):
        b = mod.Bot(); holder.append(b); return b
    r = two_table_duplicate(mk, lambda i: make_baseline(o, seed=i), pairs, 12345 + len(o), ANTE_UP)
    archs = [b.arch() for b in holder]
    print(o, 'bb100 %.0f se %.0f' % (r.bb100, r.se100), 'arch', archs, '%.1fs' % (time.time() - t), flush=True)
