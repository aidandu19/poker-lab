"""Export everything the strategy explorer shows.

  - push/fold equilibria for 2-25bb (exact, with exploitability and EV per hand)
  - the CFR solver's preflop charts: SB first action, BB vs a 2.5bb open, BB vs a limp
  - EV of each action per hand class at those spots (sampled rollouts)
  - postflop: how the solver's betting changes with hand strength
  - exploitability lower bound of every training checkpoint
"""
import json
import time
from pathlib import Path

import numpy as np

from pokerlab.cards import class_name
from pokerlab.engine import BB
from pokerlab.solver import mccfr
from pokerlab.solver.best_response import action_values, exploitability_lower_bound
from pokerlab.solver.pushfold import PushFoldGame
from pokerlab.solver.tree import CALL, DECISION, RAISE

OUT = Path(__file__).resolve().parents[1] / "site" / "data"
OUT.mkdir(parents=True, exist_ok=True)
r3 = lambda a: [round(float(x), 3) for x in a]  # noqa: E731

# ---- push/fold ------------------------------------------------------------
t = time.time()
pf = {"names": [class_name(i) for i in range(169)], "stacks": {}}
for S in range(2, 26):
    g = PushFoldGame(S)
    s = g.solve(1500, log_every=10)
    share = lambda x: float((x * g.wi).sum() / g.wi.sum())  # noqa: E731
    pf["stacks"][S] = {"shove": r3(s.shove), "call": r3(s.call),
                       "ev_shove": r3(s.ev_shove), "ev_call": r3(s.ev_call),
                       "value_sb": round(s.game_value_sb, 4),
                       "exploitability_mbb": round(s.exploitability_mbb, 4),
                       "shove_share": round(share(s.shove), 3), "call_share": round(share(s.call), 3)}
    if S == 10:
        pf["curve"] = [[int(i), round(float(e), 4)] for i, e in s.curve]
json.dump(pf, open(OUT / "pushfold.json", "w"))
print(f"push/fold done in {time.time() - t:.0f}s", flush=True)

# ---- CFR solver charts ----------------------------------------------------
tree, pol, edges, iters = mccfr.load()
lib = mccfr.make_library(300_000, seed=4242, n_buckets=mccfr.BUCKETS[1])
# use the trained policy's own bucket edges so buckets mean the same thing
from pokerlab.solver import abstraction as ab  # noqa: E402
lib.buckets = ab.bucketize(lib.cards, lib.feats, edges, ab.CLASS_LUT)
lib.edges = edges
args = (tree.kind, tree.player, tree.street, tree.nact, tree.child, tree.t0, tree.t1,
        tree.folder, tree.info_base)


def label(node, k):
    ak = tree.act_kind[node, k]
    if ak == 0:
        return "fold"
    if ak == CALL:
        return "call" if tree.c0[node] != tree.c1[node] else "check"
    me = tree.player[node]
    t_me = tree.t0[node] if me == 0 else tree.t1[node]
    c_me = tree.c0[node] if me == 0 else tree.c1[node]
    if t_me + tree.act_to[node, k] - c_me >= 100 * BB:
        return "all-in"
    if tree.street[node] == 0:
        return f"raise {tree.act_to[node, k] / BB:g}bb"
    c_op = tree.c1[node] if me == 0 else tree.c0[node]
    pot = tree.t0[node] + tree.t1[node]
    return f"bet {(tree.act_to[node, k] - c_op) / (pot + c_op - c_me):.0%}"


def find_child(node, kind, to=None):
    for k in range(tree.nact[node]):
        if tree.act_kind[node, k] == kind and (to is None or tree.act_to[node, k] == to):
            return tree.child[node, k]
    raise KeyError


root = 0
bb_vs_open = find_child(root, RAISE, 250)
bb_vs_limp = find_child(root, CALL)
spots = {"sb_open": (root, 0, "Button, first to act"),
         "bb_vs_open": (bb_vs_open, 1, "Big blind facing a 2.5bb open"),
         "bb_vs_limp": (bb_vs_limp, 1, "Big blind after a limp")}
cls0 = lib.buckets[:, 0, 0]
cls1 = lib.buckets[:, 1, 0]
charts = {}
t = time.time()
for key, (node, seat, title) in spots.items():
    na = int(tree.nact[node])
    base = tree.info_base[node]
    mix = pol[base:base + 169, :na]
    cls = cls0 if seat == 0 else cls1
    ev = np.zeros((169, na))
    se = np.zeros((169, na))
    rng = np.random.default_rng(3)
    for c in range(169):
        ids = np.where(cls == c)[0]
        ids = rng.choice(ids, size=min(len(ids), 400), replace=False)
        v = action_values(node, seat, ids.astype(np.int64), *args, lib.buckets, lib.signs, pol,
                          8, 11 + c)
        ev[c] = v[:na, 0] / BB
        se[c] = v[:na, 1] / BB
    charts[key] = {"title": title, "actions": [label(node, k) for k in range(na)],
                   "mix": [r3(m) for m in mix], "ev": [r3(e) for e in ev],
                   "se": [r3(e) for e in se]}
    print(f"chart {key} in {time.time() - t:.0f}s", flush=True)

# postflop: BB's first flop decision after open-call, by EHS^2 bucket
flop = tree.child[find_child(bb_vs_open, CALL), 0]
na = int(tree.nact[flop])
post = {"title": "Big blind, first to act on the flop after calling an open",
        "actions": [label(flop, k) for k in range(na)],
        "mix": [r3(pol[tree.info_base[flop] + b, :na]) for b in range(mccfr.BUCKETS[1])]}
# and the button's response to a check
ip = find_child(flop, CALL)
na2 = int(tree.nact[ip])
post_ip = {"title": "Button on the flop after the big blind checks",
           "actions": [label(ip, k) for k in range(na2)],
           "mix": [r3(pol[tree.info_base[ip] + b, :na2]) for b in range(mccfr.BUCKETS[1])]}

# ---- exploitability across training --------------------------------------
cache = mccfr.DATA / "cache"
curve = []
for f in sorted(cache.glob("policy_*.npz"), key=lambda p: int(p.stem.split("_")[1])):
    tr, p, _, it = mccfr.load(f)
    m, e = exploitability_lower_bound(tr, p, lib, iters=4_000_000, eval_hands=4_000_000)
    curve.append({"iterations": int(f.stem.split("_")[1]), "mbb": round(m, 1), "se": round(e, 1)})
    print("BR", curve[-1], flush=True)
m, e = exploitability_lower_bound(tree, pol, lib, iters=4_000_000, eval_hands=4_000_000)
curve.append({"iterations": iters, "mbb": round(m, 1), "se": round(e, 1), "final": True})
print("BR final", curve[-1], flush=True)
uni = np.zeros_like(pol)
for n in np.where(tree.kind == DECISION)[0]:
    b0 = tree.info_base[n]
    uni[b0:b0 + mccfr.BUCKETS[tree.street[n]], :tree.nact[n]] = 1 / tree.nact[n]
mu, eu = exploitability_lower_bound(tree, uni, lib, iters=4_000_000, eval_hands=4_000_000)

train = json.load(open(mccfr.DATA / "hunl_training.json"))
json.dump({"names": [class_name(i) for i in range(169)], "charts": charts,
           "flop_bb": post, "flop_ip": post_ip, "exploitability": curve,
           "uniform_mbb": round(mu, 1), "training": train,
           "tree": {"nodes": int(tree.n), "decisions": int((tree.kind == DECISION).sum()),
                    "infosets": int(tree.n_info), "buckets": list(mccfr.BUCKETS)}},
          open(OUT / "solver.json", "w"))
print("done")
