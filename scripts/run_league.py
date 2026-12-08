"""Round-robin duplicate league between every bot, plus the analysis the
site needs: win-rate matrix with 95% intervals, hands needed to separate
skill from luck, bankroll and risk of ruin, exploiter learning curves and
sample hands for the replay.

    python scripts/run_league.py --pairs 25000 --workers 4
"""
import argparse
import itertools
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from pokerlab.agents.cfr_agent import CFRAgent
from pokerlab.agents.exploit import ExploitAgent
from pokerlab.agents.styles import STYLES, StyleAgent
from pokerlab.arena import (bankroll_for, bootstrap_paths, duplicate_match, max_drawdown,
                            risk_of_ruin)

OUT = Path(__file__).resolve().parents[1] / "site" / "data"

BOTS = {
    "solver": ("Solver (CFR)", "Plays the average strategy of external-sampling MCCFR on an "
               "abstract 100bb heads-up game. Aims to be hard to exploit, not to exploit."),
    "exploit": ("Exploiter", "Starts tight-aggressive, reads the opponent with Beta priors "
                "and shifts its bluffing, value and calling thresholds to punish leaks."),
    **{k: (s.name, s.blurb) for k, s in STYLES.items()},
}


def make(key, seed):
    if key == "solver":
        return CFRAgent(seed=seed)
    if key == "exploit":
        return ExploitAgent(seed=seed)
    return StyleAgent(key, seed=seed)


def job(args):
    a, b, pairs, seed, keep = args
    t = time.time()
    r = duplicate_match(lambda: make(a, seed), lambda: make(b, seed + 1), pairs, seed=seed,
                        keep_samples=keep)
    return a, b, r, time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=25_000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--keep", type=int, default=12)
    a = ap.parse_args()
    keys = list(BOTS)
    jobs = [(x, y, a.pairs, 1000 + 37 * i, a.keep)
            for i, (x, y) in enumerate(itertools.combinations(keys, 2))]
    results = {}
    t0 = time.time()
    with Pool(a.workers) as pool:
        for x, y, r, dt in pool.imap_unordered(job, jobs):
            results[(x, y)] = r
            print(f"{x:>8} vs {y:<8} {r.bb100:+8.1f} ± {r.ci95:5.1f} bb/100  ({dt:.0f}s)",
                  flush=True)
    print(f"league done in {time.time() - t0:.0f}s")

    matrix = {}
    for (x, y), r in results.items():
        s = r.summary()
        matrix[f"{x}|{y}"] = s
        flip = dict(s, a=s["b"], b=s["a"], bb100=-s["bb100"])
        matrix[f"{y}|{x}"] = flip

    # each bot vs the field: equal-weight average over its matchups
    board, bank, series_out = [], {}, {}
    for k in keys:
        rows = [(r, 1 if x == k else -1) for (x, y), r in results.items() if k in (x, y)]
        means = [sgn * r.bb100 for r, sgn in rows]
        cis = [r.ci95 for r, _ in rows]
        edge = float(np.mean(means))
        ci = float(math.sqrt(sum(c * c for c in cis)) / len(cis))
        # per-hand results vs the field, interleaved from every matchup
        hands = np.stack([sgn * r.hand_bb for r, sgn in rows], 1).ravel()  # interleaved by hand
        mu, sd = hands.mean(), hands.std(ddof=1)
        pairs = np.concatenate([sgn * r.pair_bb for r, sgn in rows])
        sd_dup = pairs.std(ddof=1) / math.sqrt(2)
        need_plain = (1.96 * sd / abs(mu)) ** 2 if mu else math.inf
        need_dup = (1.96 * sd_dup / abs(mu)) ** 2 if mu else math.inf
        b5 = bankroll_for(mu, sd, 0.05)
        b1 = bankroll_for(mu, sd, 0.01)
        board.append({"key": k, "name": BOTS[k][0], "blurb": BOTS[k][1],
                      "bb100": round(edge, 2), "ci95": round(ci, 2),
                      "sd_hand": round(float(sd), 2), "sd_dup": round(float(sd_dup), 2),
                      "sharpe_1k": round(float(mu / sd * math.sqrt(1000)), 3),
                      "hands_needed_plain": None if not math.isfinite(need_plain) else int(need_plain),
                      "hands_needed_dup": None if not math.isfinite(need_dup) else int(need_dup),
                      "bankroll_bb_5pct": None if not math.isfinite(b5) else round(b5),
                      "bankroll_bb_1pct": None if not math.isfinite(b1) else round(b1)})
        paths = bootstrap_paths(hands, 20_000, 400, seed=7)
        pts = np.linspace(0, 19_999, 101).astype(int)
        q = np.percentile(paths[:, pts], [5, 25, 50, 75, 95], axis=0)
        dd = np.array([max_drawdown(p) for p in paths])
        ruin_curve = [{"buyins": bi, "ruin": round(risk_of_ruin(mu, sd, bi * 100), 4)}
                      for bi in (5, 10, 15, 20, 30, 40, 60, 80, 100)]
        bank[k] = {"hands": pts.tolist(), "q": np.round(q, 1).tolist(),
                   "examples": np.round(paths[:6, pts], 1).tolist(),
                   "drawdown_p50": round(float(np.median(dd)), 1),
                   "drawdown_p95": round(float(np.percentile(dd, 95)), 1),
                   "ruin": ruin_curve}
        # running estimate with its 95% band, to show luck fading into skill
        csum = np.cumsum(hands[: 40_000])
        n = np.arange(1, len(csum) + 1)
        idx = np.unique(np.geomspace(50, len(csum), 80).astype(int)) - 1
        est = csum[idx] / n[idx] * 100
        band = 1.96 * sd / np.sqrt(n[idx]) * 100
        series_out[k] = {"n": (idx + 1).tolist(), "est": np.round(est, 1).tolist(),
                         "band": np.round(band, 1).tolist()}
    board.sort(key=lambda r: -r["bb100"])

    # exploiter learning: cumulative bb vs each opponent, first 5,000 hands
    learn = {}
    for (x, y), r in results.items():
        if "exploit" in (x, y):
            opp = y if x == "exploit" else x
            sgn = 1 if x == "exploit" else -1
            c = np.cumsum(sgn * r.pair_bb[:2500])
            learn[opp] = np.round(c[::25], 1).tolist()

    samples = []
    for (x, y), r in results.items():
        for h in r.samples:
            h["match"] = [x, y]
            samples.append(h)

    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({"bots": {k: {"name": v[0], "blurb": v[1]} for k, v in BOTS.items()},
               "order": [r["key"] for r in board], "leaderboard": board, "matrix": matrix,
               "pairs_per_match": a.pairs, "hands_total": 2 * a.pairs * len(jobs)},
              open(OUT / "league.json", "w"))
    json.dump({"bankroll": bank, "running": series_out, "exploiter": learn},
              open(OUT / "risk.json", "w"))
    json.dump(samples, open(OUT / "hands_league.json", "w"))
    print(json.dumps(board, indent=1))


if __name__ == "__main__":
    main()
