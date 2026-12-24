"""Offline single-street bucket-game CFR+ solver (coarse postflop abstraction).

Each street is modelled as: both players hold a strength bucket (uniform),
pot = 1, effective stack behind = S (SPR). OOP acts first. Bets 0.5/1.0 pot,
raises pot-size (pot-limit), max 3 aggressive actions, then showdown where
P(i beats j) = Phi((x_i - x_j)/sigma) (sigma models draws left to come).
Writes postflop_table.py.
"""
import math
import numpy as np

NB = 16
X = (np.arange(NB) + 0.5) / NB
SIG = {1: 0.30, 2: 0.20, 3: 0.015}
SPRS = [0.6, 1.2, 2.5, 5.0, 10.0]
BETS = [0.5, 1.0]


def winmat(sig):
    d = (X[:, None] - X[None, :]) / sig
    P = 0.5 * (1 + np.vectorize(math.erf)(d / math.sqrt(2)))
    np.fill_diagonal(P, 0.5)
    return P   # P[i,j] = prob OOP bucket i beats IP bucket j


class Node:
    pass


def build(S, inv, player, nagg, hist, nodes):
    """inv = [oop, ip] invested this street. player 0 = OOP."""
    n = Node(); n.hist = hist; n.player = player; n.kids = []; n.labels = []; n.term = None
    opp = inv[1 - player]; me = inv[player]; tc = opp - me
    if tc > 0:
        t = Node(); t.term = "fold"; t.folder = player; t.inv = list(inv)
        n.kids.append(t); n.labels.append("f")
    # check / call
    ci = list(inv); ci[player] = opp
    if tc == 0 and player == 0 and hist == "":
        n.kids.append(build(S, ci, 1, nagg, "k", nodes)); n.labels.append("k")
    else:
        t = Node(); t.term = "sd"; t.inv = ci
        n.kids.append(t); n.labels.append("c")
    if nagg < 3 and opp < S - 1e-9:
        pot = 1 + inv[0] + inv[1]
        if tc == 0:
            sizes = [min(b * pot, S) for b in BETS]
            labs = ["b%g" % b for b in BETS]
        else:
            sizes = [min(opp + pot + tc, S)]
            labs = ["r"]
        seen = set()
        for s, lab in zip(sizes, labs):
            key = round(s, 6)
            if key in seen:
                continue
            seen.add(key)
            ri = list(inv); ri[player] = s
            n.kids.append(build(S, ri, 1 - player, nagg + 1, hist + lab, nodes)); n.labels.append(lab)
    nodes.append(n)
    n.reg = np.zeros((NB, len(n.kids))); n.ssum = np.zeros((NB, len(n.kids)))
    return n


def solve(S, sig, iters=3000):
    nodes = []
    root = build(S, [0.0, 0.0], 0, 0, "", nodes)
    P = winmat(sig)
    for nd in nodes:
        for k in nd.kids:
            if k.term == "fold":
                # OOP value relative to having 0.5 in already
                if k.folder == 0:
                    k.M = -(0.5 + k.inv[0])
                else:
                    k.M = 0.5 + k.inv[1]
            elif k.term == "sd":
                pot = 1 + k.inv[0] + k.inv[1]
                k.M = pot * P - (0.5 + k.inv[0])

    def strat(nd):
        r = nd.reg; s = r.sum(1, keepdims=True)
        return np.where(s > 0, r / np.where(s > 0, s, 1), 1.0 / r.shape[1])

    def cfr(nd, ro, ri, it):
        if nd.term:
            M = nd.M
            if np.isscalar(M):
                return M * ri.sum() * np.ones(NB), -M * ro.sum() * np.ones(NB)
            return M @ ri, -(M.T @ ro)
        s = strat(nd); vo, vi = [], []
        for a, k in enumerate(nd.kids):
            if nd.player == 0:
                a0, a1 = cfr(k, ro * s[:, a], ri, it)
            else:
                a0, a1 = cfr(k, ro, ri * s[:, a], it)
            vo.append(a0); vi.append(a1)
        if nd.player == 0:
            V = np.stack(vo, 1); nv = (V * s).sum(1)
            nd.reg = np.maximum(nd.reg + V - nv[:, None], 0); nd.ssum += it * ro[:, None] * s
            return nv, sum(vi)
        V = np.stack(vi, 1); nv = (V * s).sum(1)
        nd.reg = np.maximum(nd.reg + V - nv[:, None], 0); nd.ssum += it * ri[:, None] * s
        return sum(vo), nv

    one = np.ones(NB)
    for it in range(1, iters + 1):
        vo, vi = cfr(root, one, one, it)
    out = {}
    for nd in nodes:
        s = nd.ssum.sum(1, keepdims=True)
        a = np.where(s > 0, nd.ssum / np.where(s > 0, s, 1), 1.0 / nd.ssum.shape[1])
        out[nd.hist] = (nd.labels, a)
    return out, vo.mean() / NB


tables = {}
for st in (1, 2, 3):
    for si, S in enumerate(SPRS):
        out, v = solve(S, SIG[st])
        print("street", st, "spr", S, "OOP value", round(v, 4), "nodes", len(out))
        tables[(st, si)] = out

with open("/home/claude/poker-lab/arena/work/g1-solver/postflop_table.py", "w") as f:
    f.write("SPRS = %r\nNB = %d\nPOST = {\n" % (SPRS, NB))
    for key, out in tables.items():
        f.write(" %r: {\n" % (key,))
        for h, (labs, a) in out.items():
            f.write("  %r: (%r, [%s]),\n" % (h, labs, ",".join(
                "(" + ",".join("%d" % round(x * 100) for x in row) + ")" for row in a)))
        f.write(" },\n")
    f.write("}\n")

# print a sample
labs, a = tables[(3, 3)][""]
print("river spr5 OOP root", labs); print(np.round(a, 2))
labs, a = tables[(3, 3)]["k"]
print("river spr5 IP vs check", labs); print(np.round(a, 2))
labs, a = tables[(1, 3)]["k"]
print("flop spr5 IP vs check", labs); print(np.round(a, 2))
