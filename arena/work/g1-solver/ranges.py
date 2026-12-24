"""Flop-start bucket distributions per pot type, from the preflop solution."""
import numpy as np, sys
from cdf_table import CDF
from preflop_table import PF
from pokerlab.cards import class_combos, equity_vs_random
NB = int(sys.argv[1])
rng = np.random.default_rng(11)
def pct(eq):
    q = np.array(CDF[1]); return float(np.interp(eq, q, np.linspace(0, 1, len(q))))
B = np.zeros((169, NB))
for c in range(169):
    combos = class_combos(c)
    for k in range(120):
        h = combos[k % len(combos)]
        deck = [x for x in range(52) if x not in h]
        fl = np.array(rng.choice(deck, 3, replace=False), dtype=np.int64)
        B[c, min(NB - 1, int(pct(equity_vs_random(h[0], h[1], fl, 150)) * NB))] += 1
B /= B.sum(1, keepdims=True)
ncomb = np.array([len(class_combos(c)) for c in range(169)], float)
ncomb = np.array([len(class_combos(c)) for c in range(169)], float)
acc = {t: [np.zeros(169), np.zeros(169)] for t in ("limp", "srp", "lrp", "3bp")}
def walk(node, rs, rb):
    labels, rows = PF[node]
    A = np.array(rows, float) / 100.0
    A /= A.sum(1, keepdims=True)
    player = 0 if (node == "" or node.count("r") % 2 == 0 and node[:1] != "l") else 1
    # determine player to act: SB first; after "l" BB; each raise switches
    acts = (1 if node.startswith("l") else 0) + node.count("r")
    player = acts % 2 if node else 0
    if node.startswith("l"):
        player = (1 + node.count("r")) % 2
    for a, lab in enumerate(labels):
        ns, nb = (rs * A[:, a], rb) if player == 0 else (rs, rb * A[:, a])
        if lab == "f":
            continue
        if lab == "c":
            if node == "":
                walk("l", ns, nb); continue
            nr = node.count("r")
            if nr >= 3 or "2950" in node:
                continue  # all-in
            t = "limp" if node == "l" else ("3bp" if nr >= 2 else ("lrp" if node.startswith("l") else "srp"))
            acc[t][0] += ns * (nb @ ncomb); acc[t][1] += nb * (ns @ ncomb)
            continue
        walk(node + lab, ns, nb)
walk("", np.ones(169), np.ones(169))
out = {}
for t, (rs, rb) in acc.items():
    ws, wb = rs * ncomb, rb * ncomb
    ip = ws @ B; oop = wb @ B          # SB is IP postflop, BB is OOP
    out[t + "_ip"] = ip / ip.sum(); out[t + "_oop"] = oop / oop.sum()
    print(t, "mass", round(ws.sum() / 1326, 3), round(wb.sum() / 1326, 3))
    print("  ip ", np.round(out[t + "_ip"], 3)); print("  oop", np.round(out[t + "_oop"], 3))
np.savez("ranges.npz", **out)
