import sys, importlib.util, numpy as np
sys.path.insert(0, '/home/claude/poker-lab')
from pokerlab.engine import play_hand
from pokerlab.lab.baselines import make_baseline
from pokerlab.lab.variants import ANTE_UP
spec = importlib.util.spec_from_file_location("b", sys.argv[1]); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
o = sys.argv[2]
b = mod.Bot(); opp = make_baseline(o, seed=3)
rng = np.random.default_rng(5)
for i in range(int(sys.argv[3])):
    deck = rng.permutation(52)[:9]
    before = dict(b.ll)
    r = play_hand([b, opp], deck, hand_id=i, rules=ANTE_UP)
    acts = [(a['street'], a['seat'], a['kind'], a.get('amount')) for a in r.actions if 'seat' in a and a['kind'] != 'post']
    rep = mod._replay([x for x in acts])
    for s in rep:
        if s[0] == 1 and s[2] in ('bet', 'raise'):
            print(i, s, {m: round(b._size_lik(m, s), 4) for m in ('nit','tag','station','potodds','random','unknown')})
    print(i, acts, {m: round(b.ll[m] - before[m], 1) for m in b.ll})
