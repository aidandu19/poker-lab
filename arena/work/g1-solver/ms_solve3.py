"""Multi-street (flop-turn-river) bucket-abstraction CFR+ solver.

Private strength buckets per street (NB), transitions estimated from random
deals (trans.npz), imperfect recall (strategy depends on current bucket +
public betting history). Pot = 1 at the flop, effective stack S behind.
Bets 0.5 / 1.0 pot, raise = pot (pot-limit max), max 3 aggressive actions a street.
Writes ms_table_<S>.py with nodes that are reached often enough.
"""
import sys, time
import numpy as np

z = np.load("trans.npz")
Tf, Tt = z["Tf"], z["Tt"]
NB = Tf.shape[0]
Pr = np.where(np.arange(NB)[:, None] > np.arange(NB)[None, :], 1.0, 0.0)
np.fill_diagonal(Pr, 0.5)
Pt = Tt @ Pr @ Tt.T
Pf = Tf @ Pt @ Tf.T
PEQ = {1: Pf, 2: Pt, 3: Pr}
TR = {1: Tf, 2: Tt}
BETS = [0.33, 0.66, 1.0]
MAXAGG = 3
PT = sys.argv[1]
S = float(sys.argv[2])
ITERS = int(sys.argv[3]) if len(sys.argv) > 3 else 600
RG = np.load("ranges.npz")
R_OOP, R_IP = RG[PT + "_oop"], RG[PT + "_ip"]

nodes = []


class Node:
    pass


def term_sd(inv, street):
    t = Node(); t.kind = "sd"; t.street = street
    pot = 1 + inv[0] + inv[1]
    t.M = pot * PEQ[street] - (0.5 + inv[0])
    return t


def build(street, inv, base, player, nagg, hist, key):
    """inv: total invested postflop per player [oop, ip]; base: inv at street start (equal)."""
    n = Node(); n.kind = "dec"; n.street = street; n.player = player
    n.key = key + hist; n.kids = []; n.labels = []
    opp, me = inv[1 - player], inv[player]
    tc = opp - me
    if tc > 1e-12:
        t = Node(); t.kind = "fold"
        t.M = -(0.5 + inv[0]) if player == 0 else (0.5 + inv[1])
        n.kids.append(t); n.labels.append("f")
    ci = list(inv); ci[player] = opp
    if tc <= 1e-12 and player == 0 and hist == "":
        n.kids.append(build(street, ci, base, 1, nagg, "k", key)); n.labels.append("k")
    else:
        n.kids.append(end_street(street, ci, key + hist + ("c" if tc > 1e-12 else "k")))
        n.labels.append("c" if tc > 1e-12 else "k")
    if nagg < MAXAGG and opp < S - 1e-9:
        pot = 1 + inv[0] + inv[1]
        if tc <= 1e-12:
            opts = [(min(me + b * pot, S), "b%g" % b) for b in BETS]
        else:
            opts = [(min(opp + 0.5 * (pot + tc), S), "s"), (min(opp + pot + tc, S), "r")]
        seen = set()
        for s, lab in opts:
            if round(s, 6) in seen:
                continue
            seen.add(round(s, 6))
            ri = list(inv); ri[player] = s
            n.kids.append(build(street, ri, base, 1 - player, nagg + 1, hist + lab, key))
            n.labels.append(lab)
    n.reg = np.zeros((NB, len(n.kids))); n.ssum = np.zeros((NB, len(n.kids)))
    nodes.append(n)
    return n


def end_street(street, inv, key):
    if street == 3 or inv[0] >= S - 1e-9:
        return term_sd(inv, street)
    c = Node(); c.kind = "chance"; c.T = TR[street]
    c.child = build(street + 1, inv, inv[0], 0, 0, "", key + "/")
    return c


t0 = time.time()
root = build(1, [0.0, 0.0], 0.0, 0, 0, "", "")
print("S", S, "decision nodes", len(nodes))


def strat(nd):
    r = nd.reg; s = r.sum(1, keepdims=True)
    return np.where(s > 0, r / np.where(s > 0, s, 1), 1.0 / r.shape[1])


def cfr(nd, ro, ri, it):
    k = nd.kind
    if k == "fold":
        return nd.M * ri.sum() * np.ones(NB), -nd.M * ro.sum() * np.ones(NB)
    if k == "sd":
        return nd.M @ ri, -(nd.M.T @ ro)
    if k == "chance":
        T = nd.T
        vo, vi = cfr(nd.child, T.T @ ro, T.T @ ri, it)
        return T @ vo, T @ vi
    s = strat(nd); vo, vi = [], []
    for a, kid in enumerate(nd.kids):
        if nd.player == 0:
            a0, a1 = cfr(kid, ro * s[:, a], ri, it)
        else:
            a0, a1 = cfr(kid, ro, ri * s[:, a], it)
        vo.append(a0); vi.append(a1)
    if nd.player == 0:
        V = np.stack(vo, 1); nv = (V * s).sum(1)
        nd.reg = np.maximum(nd.reg + V - nv[:, None], 0); nd.ssum += it * ro[:, None] * s
        return nv, sum(vi)
    V = np.stack(vi, 1); nv = (V * s).sum(1)
    nd.reg = np.maximum(nd.reg + V - nv[:, None], 0); nd.ssum += it * ri[:, None] * s
    return sum(vo), nv


for it in range(1, ITERS + 1):
    vo, vi = cfr(root, R_OOP.copy(), R_IP.copy(), it)
    if it % 200 == 0:
        print(it, "OOP value", round(vo @ R_OOP, 4), round(time.time() - t0, 1), "s")


def avg(nd):
    s = nd.ssum.sum(1, keepdims=True)
    return np.where(s > 0, nd.ssum / np.where(s > 0, s, 1), 1.0 / nd.ssum.shape[1])


keep = []


def reach(nd, ro, ri):
    if nd.kind in ("fold", "sd"):
        return
    if nd.kind == "chance":
        reach(nd.child, nd.T.T @ ro, nd.T.T @ ri); return
    joint = ro.sum() * ri.sum()
    if joint < 0.00005:
        return
    keep.append(nd)
    s = avg(nd)
    for a, kid in enumerate(nd.kids):
        if nd.player == 0:
            reach(kid, ro * s[:, a], ri)
        else:
            reach(kid, ro, ri * s[:, a])


reach(root, R_OOP, R_IP)
print("kept", len(keep), "of", len(nodes))
ENC = "abcdefghijklmnopqrstu"   # 0..20 -> 5% steps
tag = PT + "_" + ("%g" % S).replace(".", "_")
with open("ms_table_%s.py" % tag, "w") as f:
    f.write("MS_%s = {\n" % tag)
    for nd in keep:
        a = avg(nd)
        rows = "".join("".join(ENC[int(round(x * 20))] for x in row) for row in a)
        f.write(" %r: (%r, %r),\n" % (nd.key, "".join(l[0] if l[0] != "b" else {"b0.33": "t", "b0.66": "h", "b1": "p"}[l] for l in nd.labels), rows))
    f.write("}\n")
labs = root.labels
print("flop OOP root", labs); print(np.round(avg(root), 2))
