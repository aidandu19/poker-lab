import sys, numpy as np
sys.path.insert(0, '/home/claude/poker-lab')
from pokerlab.lab.sandbox import load_bot_class
from pokerlab.lab.baselines import make_baseline
from pokerlab.engine import play_hand, BB
from pokerlab.lab.score import derive_seed
from pokerlab.lab.variants import ANTE_UP as R
from pokerlab.cards import card_str
import importlib.util
spec = importlib.util.spec_from_file_location('b', sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
opp = sys.argv[2]
class D(m.Bot):
    def act(self, v):
        a = super().act(v)
        if v.street == 0 and sum(1 for h in v.history if h[2]=='raise') >= 3:
            w = self.w / self.w.sum()
            print('hole', [card_str(c) for c in v.hole], 'act', a.kind, a.amount, 'xtop', round(self.xtop,3), 'u', round(self.u,2),
                  'mass pct<.05', round(w[m.PCT<0.05].sum(),2), '<.15', round(w[m.PCT<0.15].sum(),2), 'stats', {k:[round(x) for x in s] for k,s in self.stats.items()})
        return a
a1, a2 = D(), D(); b1, b2 = make_baseline(opp, 3), make_baseline(opp, 4)
rng = np.random.default_rng(derive_seed(7, opp))
for i in range(int(sys.argv[3])):
    deck = rng.permutation(52)[:9]
    play_hand([a1, b1], deck, hand_id=2*i, rules=R); play_hand([b2, a2], deck, hand_id=2*i+1, rules=R)
