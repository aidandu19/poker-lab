import sys, importlib.util, numpy as np, collections
sys.path.insert(0, '/home/claude/poker-lab')
from pokerlab.engine import play_hand
from pokerlab.lab.baselines import make_baseline
from pokerlab.lab.variants import ANTE_UP
spec = importlib.util.spec_from_file_location("b", sys.argv[1]); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
o = sys.argv[2]; N = int(sys.argv[3])
rng = np.random.default_rng(99)
agg = collections.defaultdict(lambda: [0, 0.0])
for seat in (0, 1):
    b = mod.Bot(); opp = make_baseline(o, seed=7 + seat)
    for i in range(N):
        deck = rng.permutation(52)[:9]
        ag = [b, opp] if seat == 0 else [opp, b]
        r = play_hand(ag, deck, hand_id=i, rules=ANTE_UP, record_notes=False)
        b.hand_over(r, seat)
        pre = [a['kind'] for a in r.actions if 'seat' in a and a['street'] == 0 and a['kind'] != 'post']
        post = any(a['street'] > 0 for a in r.actions if 'seat' in a)
        key = (seat, '-'.join(pre)[:40], 'post' if post else 'pre')
        agg[key][0] += 1; agg[key][1] += r.payoff[seat] / 100
tot = 0
for k, (n, v) in sorted(agg.items(), key=lambda kv: kv[1][1]):
    tot += v
    if n >= 5: print(k, n, round(v, 1), round(v / n, 2))
print('total bb/100', tot / (2 * N) * 100)
