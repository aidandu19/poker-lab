"""Small self-test: N pairs vs one baseline on a private seed, with a breakdown of pnl by line."""
import sys, time, collections
import numpy as np
from pokerlab.engine import BB, play_hand
from pokerlab.lab.variants import ANTE_UP
from pokerlab.lab.sandbox import load_bot_class, Guarded
from pokerlab.lab.baselines import make_baseline

path, opp, pairs, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
cls = load_bot_class(path)
a1, a2 = Guarded(cls(), "a"), Guarded(cls(), "a")
b1, b2 = make_baseline(opp, 3), make_baseline(opp, 4)
rng = np.random.default_rng(seed)
tot = []
lines = collections.defaultdict(lambda: [0, 0.0])


def line(rec, me):
    pre = [a for a in rec.actions if "seat" in a and a["street"] == 0 and a["kind"] in ("fold", "check", "call", "bet", "raise")]
    s = "".join(("M" if a["seat"] == me else "O") + a["kind"][0] for a in pre)
    streets = max([a["street"] for a in rec.actions if "street" in a] + [0])
    return f"seat{me} {s[:10]} st{streets}{' SD' if rec.showdown else ''}"


t = time.time()
for i in range(pairs):
    deck = rng.permutation(52)[:9]
    r1 = play_hand([a1, b1], deck, hand_id=2 * i, rules=ANTE_UP, record_notes=False)
    r2 = play_hand([b2, a2], deck, hand_id=2 * i + 1, rules=ANTE_UP, record_notes=False)
    tot.append((r1.payoff[0] + r2.payoff[1]) / BB)
    for r, me in ((r1, 0), (r2, 1)):
        l = line(r, me)
        lines[l][0] += 1
        lines[l][1] += r.payoff[me] / BB
tot = np.array(tot)
print(f"{opp}: {tot.mean() / 2 * 100:.1f} bb/100 +- {1.96 * tot.std() / np.sqrt(pairs) / 2 * 100:.1f}  "
      f"{time.time() - t:.0f}s  ms/dec {a1.stats()['ms_per_decision']} err {a1.errors + a2.errors} {a1.first_error}")
if len(sys.argv) > 5:
    for k, (n, v) in sorted(lines.items(), key=lambda kv: kv[1][1])[:12]:
        print(f"  {k:<32} n={n:4d} tot={v:8.1f} per={v / n:6.2f}")
    for k, (n, v) in sorted(lines.items(), key=lambda kv: -kv[1][1])[:6]:
        print(f"  {k:<32} n={n:4d} tot={v:8.1f} per={v / n:6.2f}")
inn = a1.inner
if not hasattr(inn, "stats"): sys.exit()
if hasattr(inn, "TV"): print("  grid TV=%.3f TR=%.3f RS=%.3f M=%.3f" % (inn.TV, inn.TR, inn.RS, inn.M))
print("  params u=%.2f m=%s b=%s br=%.2f betfrac=%.2f" % (inn.u, np.round(inn.m, 3), np.round(inn.b, 2), inn.br, inn.betfrac),
      {k: (round(v[1] / max(v[0], 1), 2), round(v[2] / max(v[0], 1), 2), int(v[0])) for k, v in inn.stats.items()})
