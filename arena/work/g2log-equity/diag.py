import sys, time, collections
import numpy as np
sys.path.insert(0, '/home/claude/poker-lab')
from pokerlab.lab.sandbox import load_bot_class
from pokerlab.lab.baselines import make_baseline
from pokerlab.engine import play_hand, BB
from pokerlab.lab.score import derive_seed
from pokerlab.lab.variants import ANTE_UP as R
path, opp, pairs = sys.argv[1], sys.argv[2], int(sys.argv[3])
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 12345
cls = load_bot_class(path)
a1, a2 = cls(), cls()
b1, b2 = make_baseline(opp, 3), make_baseline(opp, 4)
rng = np.random.default_rng(derive_seed(seed, opp))
agg = collections.defaultdict(lambda: [0, 0.0])
tot = []
t = time.time()
def line(rec, me):
    pre = ''.join(('M' if a['seat'] == me else 'o') + a['kind'][0] for a in rec.actions if a.get('street') == 0 and a['kind'] in ('fold', 'call', 'check', 'raise', 'bet'))
    post = 'sd' if rec.showdown else 'nosd'
    return ('SB ' if me == 0 else 'BB ') + pre[:8] + ' ' + post
for i in range(pairs):
    deck = rng.permutation(52)[:9]
    r1 = play_hand([a1, b1], deck, hand_id=2*i, record_notes=False, rules=R)
    r2 = play_hand([b2, a2], deck, hand_id=2*i+1, record_notes=False, rules=R)
    for r, me in ((r1, 0), (r2, 1)):
        k = line(r, me); agg[k][0] += 1; agg[k][1] += r.payoff[me] / BB
    tot.append((r1.payoff[0] + r2.payoff[1]) / BB)
tot = np.array(tot)
print(f"{opp}: {tot.mean()/2*100:+.1f} bb/100 se {tot.std()/np.sqrt(pairs)/2*100:.1f}  {time.time()-t:.0f}s")
for k, (n, s) in sorted(agg.items(), key=lambda x: x[1][1]):
    if n >= 5: print(f"  {k:24s} n={n:4d} tot={s:+8.1f}bb avg={s/n:+.2f}")
