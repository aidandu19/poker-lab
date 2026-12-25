"""Build site/data/arena.json from the build log and the sealed results.

    python scripts/build_arena_site.py [--results arena/results/sealed.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pokerlab.lab.baselines import FIELD, LABELS  # noqa: E402
from pokerlab.lab.ledger import Ledger  # noqa: E402


def short(e):
    p, k = e["payload"], e["kind"]
    if k == "backtest":
        fs = p.get("field_score")
        return (f"try {p['n']}: " + (f"{fs:+.1f} bb/100" if fs is not None else p.get("gate", "")))
    if k == "submit":
        return f"submitted {p['path'].split('/')[-1]}"
    if k == "brief":
        return f"brief: {p['family']} ({p['arm']})"
    if k == "seal_commit":
        return f"sealed-deck commitment {p['commitment'][:16]}"
    if k == "freeze":
        return f"submissions frozen: {p['gen']}"
    if k == "judge_scores":
        return f"sealed scoring: secret revealed {p['seed_secret_revealed'][:16]}"
    return p.get("text", k)[:160]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "arena/results/sealed.json"))
    ap.add_argument("--out", default=str(ROOT / "site/data/arena.json"))
    a = ap.parse_args()
    L = Ledger(ROOT / "arena/ledger.jsonl")
    ok, msg = L.verify()
    res = json.loads(Path(a.results).read_text()) if Path(a.results).exists() else None
    sealed = {r["agent"]: r for r in (res["submissions"] if res else [])}
    hp = Path(a.results).with_name("sealed_heldout.json")
    held = json.loads(hp.read_text()) if hp.exists() else None
    heldd = {r["agent"]: r for r in (held["submissions"] if held else [])}
    fp = Path(a.results).with_name("final_table.json")
    if fp.exists():
        Path(a.out).with_name("final_table.json").write_text(fp.read_text())
    agents = []
    for b in L.of("brief"):
        ag = b["actor"]
        tries = []
        for e in L.of("backtest", ag):
            p = e["payload"]
            tries.append({"n": p["n"], "seq": e["seq"], "ts": e["ts"], "score": p.get("field_score"),
                          "se": p.get("se"), "pairs": p.get("pairs"), "hyp": p["hypothesis"],
                          "per": p.get("per_opp"), "gate": p.get("gate"), "hash": e["hash"][:12]})
        sub = L.of("submit", ag)
        dnf = [n["payload"]["text"] for n in L.of("dnf") if n["payload"].get("agent") == ag]
        s = sealed.get(ag)
        notes = sub[0]["payload"]["notes"] if sub else ""
        agents.append({"id": ag, "gen": b["payload"]["gen"], "family": b["payload"]["family"],
                       "arm": b["payload"]["arm"], "tries": tries,
                       "submitted": sub[0]["payload"]["backtested_as"] if sub else None,
                       "dnf": dnf[0] if dnf else None, "notes": notes,
                       "sealed": s and s["sealed"], "sealed_se": s and s["sealed_se"],
                       "sealed_per": s and s["per_opp"], "dev": s and s["dev"], "dev_se": s and s["dev_se"],
                       "allowance": s and s["selection_allowance"],
                       "vs_best": s and s["vs_best_baseline"], "vs_best_se": s and s["vs_best_se"],
                       "p_holm": s and s["p_holm"], "errors": s and s["errors"],
                       "timeouts": s and s["timeouts"], "ms": s and s["ms_per_decision"],
                       "heldout": heldd.get(ag, {}).get("sealed"),
                       "heldout_se": heldd.get(ag, {}).get("sealed_se")})
    ledger = [{"seq": e["seq"], "ts": e["ts"], "kind": e["kind"], "actor": e["actor"],
               "hash": e["hash"][:12], "prev": e["prev"][:12], "text": short(e),
               "hyp": e["payload"].get("hypothesis")} for e in L.entries()]
    # the experiment: generation 2 with the log vs without, paired by family
    exp = []
    fam = {}
    for ag in agents:
        if ag["gen"] in ("g2log", "g2fresh"):
            fam.setdefault(ag["family"], {})[ag["gen"]] = ag
    for f, d in sorted(fam.items()):
        if "g2log" in d and "g2fresh" in d:
            x, y = d["g2log"], d["g2fresh"]
            exp.append({"family": f, "log": x["sealed"], "fresh": y["sealed"],
                        "log_se": x["sealed_se"], "fresh_se": y["sealed_se"],
                        "log_h": x["heldout"], "fresh_h": y["heldout"]})
    out = {"verify": msg, "chain_ok": ok, "sealed": res is not None,
           "variant": res["variant"] if res else None,
           "pairs": res["pairs_per_opponent"] if res else None,
           "seed_from": res["seed_from"] if res else None, "secret": res["secret"] if res else None,
           "best_baseline": res["best_baseline"] if res else None,
           "baselines": res["baselines"] if res else [],
           "heldout_baselines": held["baselines"] if held else [],
           "heldout_pairs": held["pairs_per_opponent"] if held else None, "top_pairs": res["top_pairs"] if res else [],
           "field": [LABELS[o] for o in FIELD], "field_keys": FIELD, "labels": LABELS,
           "agents": agents, "ledger": ledger, "experiment": exp}
    Path(a.out).write_text(json.dumps(out, separators=(",", ":")))
    print("wrote", a.out, len(agents), "agents", len(ledger), "log entries", msg)


if __name__ == "__main__":
    main()
