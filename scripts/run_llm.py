"""Play the LLM agent against a bot in duplicate and audit its explanations.

    python scripts/run_llm.py --pairs 50 --opponent tag --backend api
    python scripts/run_llm.py --pairs 30 --backend cli      # uses `claude -p`

Writes site/data/llm.json: win rate with a 95% interval, how often its
calls and folds agree with its own stated equity and the pot odds, how
far its stated equity is from the true equity vs a random hand, and
sample explanations.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from pokerlab.agents.cfr_agent import CFRAgent
from pokerlab.agents.llm_agent import LLMAgent
from pokerlab.agents.styles import STYLES, StyleAgent
from pokerlab.arena import duplicate_match
from pokerlab.cards import card_str

OUT = Path(__file__).resolve().parents[1] / "site" / "data"


def audit(log):
    facing = [d for d in log if d["pot_odds"] > 0 and d["action"] in ("call", "fold")]
    ok = sum((d["action"] == "call") == (d["equity_estimate"] >= d["pot_odds"]) for d in facing)
    gaps = [abs(d["equity_estimate"] - d["equity_vs_random"]) for d in log]
    return (ok / len(facing) if facing else float("nan"),
            float(np.mean(gaps)) if gaps else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=50)
    ap.add_argument("--opponent", default="tag")
    ap.add_argument("--backend", default="api", choices=["api", "cli"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--give-equity", action="store_true")
    a = ap.parse_args()
    log = []
    kw = {"backend": a.backend, "give_equity": a.give_equity, "log": log}
    if a.model:
        kw["model"] = a.model
    agent = LLMAgent(**kw)
    opp_name = "Solver (CFR)" if a.opponent == "solver" else STYLES[a.opponent].name
    make_opp = (lambda: CFRAgent(seed=5)) if a.opponent == "solver" else \
        (lambda: StyleAgent(a.opponent, seed=5))
    r = duplicate_match(lambda: agent, make_opp, a.pairs, seed=314, keep_samples=2 * a.pairs)
    consistent, mae = audit(log)
    real = [d for d in log]
    ex = []
    for h in r.samples:
        for act in h["actions"]:
            n = act.get("note") or {}
            if n.get("explanation") and len(ex) < 8 and act["street"] > 0:
                seat = act["seat"]
                ex.append({"cards": " ".join(h["holes"][seat]),
                           "board": " ".join(h["board"][:[0, 3, 4, 5][act["street"]]]),
                           "action": act["kind"] + (f" to {act['amount'] / 100:g}bb"
                                                    if act["kind"] in ("bet", "raise") else ""),
                           **{k: n[k] for k in ("explanation", "equity_estimate",
                                                "equity_vs_random", "pot_odds")}})
    s = {"bb100": r.bb100, "ci95": r.ci95, "hands": 2 * a.pairs, "consistent": consistent,
         "mae_equity": mae, "fallback": agent.failures / max(agent.calls, 1),
         "calls": agent.calls}
    verdict = "consistent with" if consistent >= 0.8 else "often at odds with"
    out = {"opponent": opp_name, "model": agent.model, "backend": a.backend,
           "give_equity": a.give_equity, "summary": s,
           "headline": (f"Over {2 * a.pairs} hands against the {opp_name}, the LLM's calls and "
                        f"folds were {verdict} its own stated numbers "
                        f"({consistent:.0%} of the time), and it ran at {r.bb100:+.0f} bb/100 "
                        f"(±{r.ci95:.0f}). Small sample: treat the win rate as indicative."),
           "points": [[round(d["equity_vs_random"], 3), round(d["equity_estimate"], 3)]
                      for d in real],
           "examples": ex, "log": log}
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / "llm.json", "w"), indent=1)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
