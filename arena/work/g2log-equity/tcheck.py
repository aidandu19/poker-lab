import sys, numpy as np, time
sys.path.insert(0, '/home/claude/poker-lab')
from pokerlab.lab.sandbox import load_bot_class, Guarded
from pokerlab.lab.baselines import make_baseline
from pokerlab.engine import play_hand
from pokerlab.lab.variants import ANTE_UP as R
t0=time.time(); cls = load_bot_class(sys.argv[1]); print('load', round(time.time()-t0,2))
for opp in sys.argv[2:]:
    t0=time.time(); g = Guarded(cls(), 'x'); print('ctor', round(time.time()-t0,2))
    b = make_baseline(opp, 3); rng = np.random.default_rng(5); first=[]
    for i in range(400):
        play_hand([g, b] if i % 2 == 0 else [b, g], rng.permutation(52)[:9], hand_id=i, rules=R)
        if i < 3: first.append(round(g.spent*1000))
    print(opp, g.stats(), 'spent after first hands ms', first)
