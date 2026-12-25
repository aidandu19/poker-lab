import sys, collections, numpy as np
from pokerlab.engine import BB, play_hand
from pokerlab.lab.variants import ANTE_UP
from pokerlab.lab.sandbox import load_bot_class, Guarded
from pokerlab.lab.baselines import make_baseline
path, opp, pairs, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
cls = load_bot_class(path)
a1, a2 = Guarded(cls(), "a"), Guarded(cls(), "a")
b1, b2 = make_baseline(opp, 3), make_baseline(opp, 4)
rng = np.random.default_rng(seed)
pre = collections.Counter(); post = collections.defaultdict(lambda: [0, 0.0])
for i in range(pairs):
    deck = rng.permutation(52)[:9]
    for r, me in ((play_hand([a1, b1], deck, hand_id=2 * i, rules=ANTE_UP, record_notes=False), 0),
                  (play_hand([b2, a2], deck, hand_id=2 * i + 1, rules=ANTE_UP, record_notes=False), 1)):
        acts = [a for a in r.actions if "seat" in a and a["kind"] in ("fold", "check", "call", "bet", "raise")]
        p = "".join(("M" if a["seat"] == me else "O") + a["kind"][0] for a in acts if a["street"] == 0)
        pre[(me, p[:6])] += 1
        flop = any(a["street"] > 0 for a in acts) or r.showdown
        k = "flop" if flop else "pre"
        post[(me, k)][0] += 1; post[(me, k)][1] += r.payoff[me] / BB
for k, v in sorted(pre.items()):
    if v >= 8: print(k, v)
for k, v in sorted(post.items()): print(k, v[0], round(v[1], 1))
