"""Scoring: field scores, paired comparisons, multiple-testing correction and
the backtest haircut.

Common random numbers: every bot meets each field opponent on the same decks
(the deck seed depends on the opponent, not the bot). So two bots can be
compared hand-pair by hand-pair, which removes most card luck from the
difference, the same idea as comparing two managers over identical months.
"""
from __future__ import annotations

import hashlib
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ..engine import Rules
from .baselines import FIELD
from .sandbox import make_factory, two_table_duplicate


def derive_seed(seed, label: str) -> int:
    return int(hashlib.sha256(f"{seed}:{label}".encode()).hexdigest()[:12], 16)


def _job(args):
    spec, opp, rules, pairs, seed = args
    try:
        r = two_table_duplicate(make_factory(spec), make_factory(("base", opp)), pairs,
                                derive_seed(seed, opp), rules)
        return {"opp": opp, "bb100": r.bb100, "se100": r.se100, "pair_bb": r.pair_bb,
                "stats": r.stats_a, "error": None}
    except Exception as e:  # noqa: BLE001
        return {"opp": opp, "error": f"{type(e).__name__}: {e}"[:300]}


def gauntlet_many(specs: dict, rules: Rules, pairs: int, seed, field=FIELD, workers: int = 4,
                  exclude_self: bool = True) -> dict:
    """specs: label -> spec. Returns label -> {opp: result}."""
    jobs, keys = [], []
    for label, spec in specs.items():
        for opp in field:
            if exclude_self and spec == ("base", opp):
                continue
            jobs.append((spec, opp, rules, pairs, seed))
            keys.append(label)
    out: dict = {k: {} for k in specs}
    if workers <= 1:
        results = map(_job, jobs)
    else:
        ex = ProcessPoolExecutor(workers)
        results = ex.map(_job, jobs, chunksize=1)
    for label, r in zip(keys, results):
        out[label][r["opp"]] = r
    if workers > 1:
        ex.shutdown()
    return out


def field_score(per_opp: dict) -> dict:
    ok = [r for r in per_opp.values() if not r.get("error")]
    if not ok:
        return {"score": None, "se": None, "n_opp": 0}
    k = len(ok)
    score = sum(r["bb100"] for r in ok) / k
    se = math.sqrt(sum(r["se100"] ** 2 for r in ok)) / k
    return {"score": score, "se": se, "n_opp": k}


def paired_diff(a: dict, b: dict) -> dict:
    """Difference in field score between two bots, paired on identical decks.
    Opponents both bots met are used; each opponent is weighted equally."""
    opps = [o for o in a if o in b and not a[o].get("error") and not b[o].get("error")]
    if not opps:
        return {"diff": None, "se": None}
    k = len(opps)
    diff = sum((a[o]["pair_bb"] - b[o]["pair_bb"]).mean() / 2 * 100 for o in opps) / k
    var = sum(((a[o]["pair_bb"] - b[o]["pair_bb"]) / 2 * 100).var(ddof=1)
              / len(a[o]["pair_bb"]) for o in opps) / k ** 2
    return {"diff": diff, "se": math.sqrt(var), "opps": opps}


def p_two_sided(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2))


def holm(pvals: dict) -> dict:
    """Holm-Bonferroni adjusted p-values (controls the chance of any false win)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj


def expected_max_normal(k: int, draws: int = 200_000, seed: int = 7) -> float:
    """E[max of k independent standard normals]: how far the best of k noisy
    backtests sits above its true value by luck alone (if the tries were
    independent and equally good, the worst case for selection bias)."""
    if k <= 1:
        return 0.0
    rng = np.random.default_rng(seed)
    return float(rng.standard_normal((draws // k + 1, k)).max(1).mean()) if k > 50 else \
        float(rng.standard_normal((draws, k)).max(1).mean())
