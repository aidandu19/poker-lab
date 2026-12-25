"""The final table: the top submissions play each other directly.

The main score is against fixed bots. Here the agent-built bots meet each
other, which no agent could backtest against. Same duplicate rules, same
two-table setup, decks from the sealed seed with the label "final".
Also saves the biggest pots of the final match for the replay on the page.

    python scripts/arena_final.py --top 6 --pairs 3000
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pokerlab.engine import BB, play_hand  # noqa: E402
from pokerlab.lab.sandbox import make_factory  # noqa: E402
from pokerlab.lab.score import derive_seed  # noqa: E402
from pokerlab.lab.seal import scoring_seed  # noqa: E402
from pokerlab.lab.variants import ANTE_UP  # noqa: E402


def match(args):
    a, b, pa, pb, pairs, seed, keep = args
    fa, fb = make_factory(("bot", pa)), make_factory(("bot", pb))
    a1, a2, b1, b2 = fa(1), fa(2), fb(3), fb(4)
    a1.name = a2.name = a
    b1.name = b2.name = b
    rng = np.random.default_rng(derive_seed(seed, f"final:{a}:{b}"))
    out = np.empty(pairs)
    big = []
    for i in range(pairs):
        deck = rng.permutation(52)[:9]
        r1 = play_hand([a1, b1], deck, hand_id=2 * i, rules=ANTE_UP)
        r2 = play_hand([b2, a2], deck, hand_id=2 * i + 1, rules=ANTE_UP)
        out[i] = (r1.payoff[0] + r2.payoff[1]) / BB
        if keep:
            for r in (r1, r2):
                pot = abs(r.payoff[0])
                if len(big) < keep or pot > big[0][0]:
                    big.append((pot, i, r.to_json()))
                    big.sort(key=lambda x: x[0])
                    big = big[-keep:]
    return {"a": a, "b": b, "bb100": float(out.mean() / 2 * 100),
            "se": float(out.std(ddof=1) / np.sqrt(pairs) / 2 * 100),
            "cum": np.cumsum(out)[:: max(1, pairs // 300)].round(1).tolist(),
            "hands": [h for _, _, h in sorted(big, key=lambda x: x[1])]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--pairs", type=int, default=3000)
    ap.add_argument("--keep", type=int, default=24)
    a = ap.parse_args()
    res = json.loads((ROOT / "arena/results/sealed.json").read_text())
    secret = res["secret"]
    seed = scoring_seed(secret, res["seed_from"]["freeze_head"])
    top = [r["agent"] for r in res["submissions"] if r["sealed"] is not None][: a.top]
    path = {r["agent"]: str(ROOT / "arena/submissions" / r["gen"] / f"{r['agent']}.py")
            for r in res["submissions"]}
    jobs = [(x, y, path[x], path[y], a.pairs, seed, a.keep if (x, y) == (top[0], top[1]) else 0)
            for x, y in combinations(top, 2)]
    with ProcessPoolExecutor(4) as ex:
        out = list(ex.map(match, jobs))
    wins = {t: 0.0 for t in top}
    for m in out:
        wins[m["a"]] += m["bb100"]
        wins[m["b"]] -= m["bb100"]
    table = sorted(({"agent": t, "avg_bb100": round(w / (len(top) - 1), 2)} for t, w in wins.items()),
                   key=lambda r: -r["avg_bb100"])
    final = next(m for m in out if m["hands"])
    doc = {"top": top, "pairs": a.pairs, "matches": [{k: m[k] for k in ("a", "b", "bb100", "se", "cum")}
                                                     for m in out],
           "table": table, "final": {k: final[k] for k in ("a", "b", "bb100", "se", "cum", "hands")}}
    (ROOT / "arena/results/final_table.json").write_text(json.dumps(doc))
    for m in out:
        print(f"{m['a']:<20} vs {m['b']:<20} {m['bb100']:+7.1f} ± {1.96 * m['se']:.1f}")
    print(table)


if __name__ == "__main__":
    main()
