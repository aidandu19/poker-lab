"""Arena command line. Agents use `backtest` and `submit`; the coordinator
uses the rest.

    python -m pokerlab.lab backtest --agent g1-equity --bot bot.py --hypothesis "..."
    python -m pokerlab.lab submit   --agent g1-equity --bot bot.py --notes NOTES.md
    python -m pokerlab.lab log      [--agent ID] [--tail N]
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

from .baselines import FIELD, HELDOUT, LABELS
from .gate import check_file
from .ledger import Ledger
from .sandbox import GateError, file_sha
from .score import expected_max_normal, field_score, gauntlet_many, holm, p_two_sided, paired_diff
from .seal import commitment, new_secret, scoring_seed
from .variants import ANTE_UP, VARIANTS

import os

ROOT = Path(os.environ.get("ARENA_ROOT") or Path(__file__).resolve().parents[2] / "arena")
LEDGER = ROOT / "ledger.jsonl"
DEV_SEED = 20261224
MAX_BACKTESTS = 12
MAX_DEV_PAIRS = 3000


def ledger() -> Ledger:
    return Ledger(LEDGER)


def _fmt(x, nd=1):
    return "n/a" if x is None else f"{x:+.{nd}f}"


def cmd_backtest(a):
    L = ledger()
    if not L.of("brief", a.agent):
        sys.exit(f"no brief for agent {a.agent}: the coordinator issues briefs")
    if L.of("submit", a.agent):
        sys.exit("already submitted: backtests are closed for this agent")
    used = len(L.of("backtest", a.agent))
    if used >= MAX_BACKTESTS:
        sys.exit(f"backtest budget spent ({MAX_BACKTESTS}). Submit your best bot.")
    if not a.hypothesis or len(a.hypothesis) < 15:
        sys.exit("--hypothesis is required: one sentence on what this try tests and what result "
                 "would prove it wrong. It goes in the shared build log.")
    pairs = min(a.pairs, MAX_DEV_PAIRS)
    g = check_file(a.bot)
    sha = file_sha(a.bot)
    if not g.ok:
        L.append("backtest", a.agent, {"n": used + 1, "sha": sha[:16], "gate": g.summary(),
                                        "hypothesis": a.hypothesis})
        sys.exit(f"gate {g.summary()} (this still counts as a try)")
    rules = VARIANTS[a.variant]
    t = time.time()
    res = gauntlet_many({"bot": ("bot", str(Path(a.bot).resolve()))}, rules, pairs, DEV_SEED,
                        workers=a.workers)["bot"]
    fs = field_score(res)
    per = {o: (None if r.get("error") else round(r["bb100"], 1)) for o, r in res.items()}
    errs = {o: r["error"] for o, r in res.items() if r.get("error")}
    stats = [r.get("stats", {}) for r in res.values() if not r.get("error")]
    ms = max((s.get("ms_per_decision", 0) for s in stats), default=0)
    errors = sum(s.get("errors", 0) for s in stats)
    timeouts = sum(s.get("timeouts", 0) for s in stats)
    first = next((s.get("first_error") for s in stats if s.get("first_error")), None)
    payload = {"n": used + 1, "sha": sha[:16], "gate": "passed", "variant": rules.name,
               "pairs": pairs, "hypothesis": a.hypothesis,
               "field_score": None if fs["score"] is None else round(fs["score"], 2),
               "se": None if fs["se"] is None else round(fs["se"], 2), "per_opp": per,
               "ms_per_decision": ms, "errors": errors, "timeouts": timeouts,
               "first_error": first, "crashed": errs or None, "secs": round(time.time() - t, 1)}
    e = L.append("backtest", a.agent, payload)
    print(f"Backtest {used + 1}/{MAX_BACKTESTS}  ({rules.describe()}; {pairs} duplicate pairs "
          f"per opponent on the shared dev decks)")
    for o in FIELD:
        v = per.get(o)
        print(f"  vs {LABELS[o]:<16} {('crashed: ' + errs[o]) if o in errs else _fmt(v) + ' bb/100'}")
    print(f"  FIELD SCORE {_fmt(fs['score'])} bb/100  (± {1.96 * (fs['se'] or 0):.1f} at 95%)")
    print(f"  speed {ms} ms/decision, errors {errors}, time-outs {timeouts}"
          + (f", first error: {first}" if first else ""))
    print(f"  logged as entry {e['seq']} ({e['hash'][:12]})")


def cmd_submit(a):
    L = ledger()
    if not L.of("brief", a.agent):
        sys.exit(f"no brief for agent {a.agent}")
    if L.of("submit", a.agent):
        sys.exit("already submitted")
    if L.of("freeze", None) and any(f["payload"]["gen"] == a.agent.split("-")[0]
                                    for f in L.of("freeze")):
        sys.exit("submissions for this generation are frozen")
    g = check_file(a.bot)
    if not g.ok:
        sys.exit(f"gate {g.summary()}: fix and submit again")
    gen = a.agent.split("-")[0]
    dest = ROOT / "submissions" / gen
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy(a.bot, dest / f"{a.agent}.py")
    notes = Path(a.notes).read_text()[:6000] if a.notes else ""
    (dest / f"{a.agent}.md").write_text(notes)
    sha = file_sha(dest / f"{a.agent}.py")
    bts = [b for b in L.of("backtest", a.agent) if b["payload"].get("sha") == sha[:16]]
    e = L.append("submit", a.agent, {"sha": sha[:16], "path": f"arena/submissions/{gen}/{a.agent}.py",
                                      "backtested_as": [b["payload"]["n"] for b in bts],
                                      "notes": notes[:1500]})
    print(f"submitted {a.agent} ({sha[:12]}), logged as entry {e['seq']}")


def cmd_log(a):
    for e in ledger().entries()[-a.tail:]:
        if a.agent and e["actor"] != a.agent:
            continue
        p = e["payload"]
        if e["kind"] == "backtest":
            print(f"#{e['seq']} {e['actor']} backtest {p['n']}: {_fmt(p.get('field_score'))} "
                  f"± {1.96 * (p.get('se') or 0):.1f}  {p.get('gate')}  | {p['hypothesis'][:120]}")
        else:
            print(f"#{e['seq']} {e['actor']} {e['kind']}: {json.dumps(p)[:160]}")


# ---- coordinator -----------------------------------------------------------

def cmd_commit(a):
    secret, c = new_secret()
    Path(a.secret_out).write_text(secret)
    ledger().append("seal_commit", "coordinator", {"commitment": c, "note": a.note})
    print("commitment", c)


def cmd_brief(a):
    ledger().append("brief", a.agent, {"gen": a.agent.split("-")[0], "family": a.family,
                                       "arm": a.arm, "variant": ANTE_UP.describe(),
                                       "budget": MAX_BACKTESTS})
    print("brief logged for", a.agent)


def cmd_freeze(a):
    e = ledger().append("freeze", "coordinator", {"gen": a.gen})
    print("frozen", a.gen, "head", e["hash"])


def cmd_verify(a):
    ok, msg = ledger().verify()
    print(("OK " if ok else "BROKEN ") + msg)
    sys.exit(0 if ok else 1)


def cmd_judge(a):
    """Score every submission and every baseline on sealed decks."""
    import numpy as np
    L = ledger()
    secret = Path(a.secret).read_text().strip()
    commits = L.of("seal_commit")
    if not commits or commits[0]["payload"]["commitment"] != commitment(secret):
        sys.exit("secret does not match the commitment in the log")
    freezes = L.of("freeze")
    last_freeze = freezes[-1]
    seed = scoring_seed(secret, last_freeze["hash"])
    subs = {e["actor"]: e for e in L.of("submit")}
    specs = {k: ("bot", str(ROOT / e["payload"]["path"].removeprefix("arena/"))) for k, e in subs.items()}
    field = HELDOUT if a.field == "heldout" else FIELD
    specs.update({f"base:{b}": ("base", b) for b in FIELD})
    rules = VARIANTS[a.variant]
    t = time.time()
    res = gauntlet_many(specs, rules, a.pairs, seed, field=field, workers=a.workers)
    scores = {k: field_score(v) for k, v in res.items()}
    base_keys = [k for k in scores if k.startswith("base:") and scores[k]["score"] is not None]
    best_base = max(base_keys, key=lambda k: scores[k]["score"])
    # vs best baseline: compare on the opponents both met (the baseline skips itself)
    vs_best, pv = {}, {}
    for k in subs:
        d = paired_diff(res[k], res[best_base])
        vs_best[k] = d
        if d["diff"] is not None:
            pv[k] = p_two_sided(d["diff"] / d["se"]) if d["se"] else 1.0
    adj = holm(pv)
    # backtest haircut: last dev score of the submitted file vs its sealed score
    rows = []
    for k, e in subs.items():
        bts = L.of("backtest", k)
        passed = [b for b in bts if b["payload"].get("field_score") is not None]
        same = [b for b in passed if b["payload"]["sha"] == e["payload"]["sha"]]
        dev = same[-1]["payload"] if same else None
        n_tries = len(bts)
        emax = expected_max_normal(max(len(passed), 1))
        stats = [r.get("stats", {}) for r in res[k].values() if not r.get("error")]
        brief = L.of("brief", k)[0]["payload"]
        rows.append({
            "agent": k, "gen": brief["gen"], "family": brief["family"], "arm": brief["arm"],
            "sealed": round(scores[k]["score"], 2) if scores[k]["score"] is not None else None,
            "sealed_se": round(scores[k]["se"], 2) if scores[k]["se"] is not None else None,
            "per_opp": {o: round(r["bb100"], 1) for o, r in res[k].items() if not r.get("error")},
            "crashed": {o: r["error"] for o, r in res[k].items() if r.get("error")} or None,
            "dev": dev["field_score"] if dev else None, "dev_se": dev["se"] if dev else None,
            "dev_pairs": dev["pairs"] if dev else None,
            "tries": n_tries, "passed_tries": len(passed),
            "selection_allowance": round(emax * dev["se"], 2) if dev else None,
            "vs_best_baseline": None if vs_best[k]["diff"] is None else round(vs_best[k]["diff"], 2),
            "vs_best_se": None if vs_best[k]["se"] is None else round(vs_best[k]["se"], 2),
            "p_holm": round(adj.get(k, 1.0), 4),
            "errors": sum(s.get("errors", 0) for s in stats),
            "timeouts": sum(s.get("timeouts", 0) for s in stats),
            "ms_per_decision": max((s.get("ms_per_decision", 0) for s in stats), default=0),
        })
    rows.sort(key=lambda r: -(r["sealed"] if r["sealed"] is not None else -1e9))
    baselines = sorted(({"name": LABELS[k[5:]], "key": k[5:], "sealed": round(scores[k]["score"], 2),
                         "sealed_se": round(scores[k]["se"], 2),
                         "per_opp": {o: round(r["bb100"], 1) for o, r in res[k].items()
                                     if not r.get("error")}}
                        for k in base_keys), key=lambda r: -r["sealed"])
    # head-to-head ties: pairwise paired differences between the top submissions
    top = [r["agent"] for r in rows[:a.h2h]]
    h2h = []
    for i, x in enumerate(top):
        for y in top[i + 1:]:
            d = paired_diff(res[x], res[y])
            h2h.append({"a": x, "b": y, "diff": round(d["diff"], 2), "se": round(d["se"], 2),
                        "p": round(p_two_sided(d["diff"] / d["se"]), 4)})
    out = {"variant": rules.describe(), "pairs_per_opponent": a.pairs, "field": field, "seed_from": {
        "commitment": commits[0]["payload"]["commitment"], "freeze_head": last_freeze["hash"]},
        "secret": secret, "best_baseline": LABELS[best_base[5:]],
        "submissions": rows, "baselines": baselines, "top_pairs": h2h,
        "secs": round(time.time() - t, 1)}
    outdir = ROOT / "results"
    outdir.mkdir(exist_ok=True)
    (outdir / f"{a.name}.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(outdir / f"{a.name}_pairs.npz", **{
        f"{k}|{o}": r["pair_bb"].astype(np.float32) for k, v in res.items() for o, r in v.items()
        if not r.get("error")})
    L.append("judge_scores", "coordinator", {"name": a.name, "seed_secret_revealed": secret,
                                             "best_baseline": out["best_baseline"],
                                             "table": [{k: r[k] for k in ("agent", "sealed", "sealed_se",
                                                                          "dev", "tries", "p_holm")}
                                                       for r in rows]})
    print(json.dumps({k: out[k] for k in ("variant", "best_baseline", "secs")}))
    for r in rows:
        print(f"{r['agent']:<22} sealed {_fmt(r['sealed'])} ± {1.96 * (r['sealed_se'] or 0):.1f}  "
              f"dev {_fmt(r['dev'])}  tries {r['tries']}  vs best base {_fmt(r['vs_best_baseline'])} "
              f"p_holm {r['p_holm']}")
    for b in baselines:
        print(f"  base {b['name']:<16} {_fmt(b['sealed'])} ± {1.96 * b['sealed_se']:.1f}")


def cmd_note(a):
    e = ledger().append(a.kind, "coordinator", {"text": a.text, "agent": a.agent})
    print("logged", e["seq"])


def cmd_digest(a):
    """Render one generation's log as the only memory the next generation gets."""
    L = ledger()
    briefs = [e for e in L.of("brief") if e["payload"]["gen"] == a.gen]
    out = [f"# Build log digest: generation {a.gen}", "",
           "Everything below comes from the shared build log (dev-deck backtests only; nobody has "
           "seen sealed scores). Each agent's tries are in order with the hypothesis it logged.", ""]
    for b in briefs:
        ag = b["actor"]
        out.append(f"## {ag} (family: {b['payload']['family']})")
        for e in L.of("backtest", ag):
            p = e["payload"]
            per = ", ".join(f"{LABELS[o]} {v:+.0f}" for o, v in (p.get("per_opp") or {}).items()
                            if v is not None)
            out.append(f"- try {p['n']} ({p.get('pairs', '?')} pairs): field {_fmt(p.get('field_score'))} "
                       f"± {1.96 * (p.get('se') or 0):.0f}. {p['hypothesis']}")
            if per:
                out.append(f"  - per opponent: {per}")
        sub = L.of("submit", ag)
        if sub:
            sp = sub[0]["payload"]
            out.append(f"- SUBMITTED {sp['path']} (backtest tries {sp['backtested_as']})")
            out.append("")
            out.append("  Notes: " + sp["notes"].replace("\n", "\n  "))
        else:
            dnf = [n for n in L.of("dnf") if n["payload"].get("agent") == ag]
            out.append("- DID NOT SUBMIT" + (f": {dnf[0]['payload']['text']}" if dnf else ""))
        out.append("")
    Path(a.out).write_text("\n".join(out))
    print("wrote", a.out)


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m pokerlab.lab")
    s = p.add_subparsers(dest="cmd", required=True)
    b = s.add_parser("backtest")
    b.add_argument("--agent", required=True)
    b.add_argument("--bot", required=True)
    b.add_argument("--hypothesis", required=True)
    b.add_argument("--pairs", type=int, default=1000)
    b.add_argument("--variant", default="ante-up")
    b.add_argument("--workers", type=int, default=2)
    b.set_defaults(f=cmd_backtest)
    u = s.add_parser("submit")
    u.add_argument("--agent", required=True)
    u.add_argument("--bot", required=True)
    u.add_argument("--notes")
    u.set_defaults(f=cmd_submit)
    lg = s.add_parser("log")
    lg.add_argument("--agent")
    lg.add_argument("--tail", type=int, default=10_000)
    lg.set_defaults(f=cmd_log)
    c = s.add_parser("commit")
    c.add_argument("--secret-out", required=True)
    c.add_argument("--note", default="")
    c.set_defaults(f=cmd_commit)
    br = s.add_parser("brief")
    br.add_argument("--agent", required=True)
    br.add_argument("--family", required=True)
    br.add_argument("--arm", default="first")
    br.set_defaults(f=cmd_brief)
    fz = s.add_parser("freeze")
    fz.add_argument("--gen", required=True)
    fz.set_defaults(f=cmd_freeze)
    v = s.add_parser("verify")
    v.set_defaults(f=cmd_verify)
    j = s.add_parser("judge")
    j.add_argument("--secret", required=True)
    j.add_argument("--pairs", type=int, default=8000)
    j.add_argument("--variant", default="ante-up")
    j.add_argument("--workers", type=int, default=4)
    j.add_argument("--name", default="sealed")
    j.add_argument("--h2h", type=int, default=6)
    j.add_argument("--field", default="main", choices=["main", "heldout"])
    j.set_defaults(f=cmd_judge)
    n = s.add_parser("note")
    n.add_argument("--kind", required=True)
    n.add_argument("--text", required=True)
    n.add_argument("--agent", default=None)
    n.set_defaults(f=cmd_note)
    d = s.add_parser("digest")
    d.add_argument("--gen", required=True)
    d.add_argument("--out", required=True)
    d.set_defaults(f=cmd_digest)
    a = p.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
