"""Offline preflop CFR+ solver for Ante Up (30bb, 0.5bb ante, pot-limit).

169 hand classes, card-removal weights from the repo's preflop equity matrix.
Terminal values: all-in -> equity; flop seen -> pot share with a position-
and SPR-dependent equity-realisation split (zero-sum).
Writes preflop_table.py (literals for the bot).
"""
import sys
import numpy as np

z = np.load("/home/claude/poker-lab/data/preflop_equity.npz")
E, W = z["E"], z["W"]
N = 169
ANTE, STACK = 50, 3000
MAXC = STACK - ANTE  # max street commit preflop (2950)
R_EDGE = float(sys.argv[1]) if len(sys.argv) > 1 else 0.12

SB_OPENS = [200, 250, 300, 350, 400]
ISO = [300, 400]


def share_matrix(spr):
    f = min(1.0, spr / 6.0)
    ri, ro = 1 + R_EDGE * f, 1 - R_EDGE * f
    return E * ri / (E * ri + (1 - E) * ro)   # SB (in position postflop) share


class Node:
    pass


nodes = []


def build(c, player, nraise, hist):
    """c = [c0, c1] street commits (blinds included, ante excluded)."""
    n = Node()
    n.hist = hist
    n.c = list(c)
    tc = c[1 - player] - c[player]
    n.player = player
    n.kids = []
    n.labels = []
    pot_tot = c[0] + c[1] + 2 * ANTE
    # fold
    if tc > 0:
        t = Node(); t.term = "fold"; t.folder = player; t.c = list(c)
        n.kids.append(t); n.labels.append("f")
    # call / check
    cc = list(c); cc[player] = c[1 - player]
    first_limp = (hist == "" and player == 0)
    if first_limp:
        n.kids.append(build(cc, 1, 0, "l")); n.labels.append("c")
    else:
        t = Node(); t.c = cc
        t.term = "allin" if cc[0] >= MAXC else "flop"
        n.kids.append(t); n.labels.append("c")
    # raises
    if c[1 - player] < MAXC:
        pot_after = pot_tot + tc
        maxto = min(MAXC, c[1 - player] + pot_after)
        if hist == "":
            sizes = SB_OPENS
        elif hist == "l":
            sizes = ISO
        elif nraise >= 2:
            sizes = [MAXC]
        else:
            sizes = [maxto]
        for s in sizes:
            s = min(s, maxto)
            if nraise >= 2:
                s = MAXC
            cr = list(c); cr[player] = s
            n.kids.append(build(cr, 1 - player, nraise + 1, hist + "r%d" % s)); n.labels.append("r%d" % s)
    n.term = None
    n.idx = len(nodes)
    nodes.append(n)
    n.reg = np.zeros((N, len(n.kids)))
    n.ssum = np.zeros((N, len(n.kids)))
    return n


root = build([50, 100], 0, 0, "")
print("decision nodes", len(nodes))

# precompute terminal payoff matrices (SB perspective, chips relative to start)
def term_mats(t):
    t0, t1 = t.c[0] + ANTE, t.c[1] + ANTE
    pot = t0 + t1
    if t.term == "fold":
        v = (pot - t0) if t.folder == 1 else -t0
        return v
    if t.term == "allin":
        S = E
    else:
        spr = (STACK - t0) / pot
        S = share_matrix(spr)
    return pot * S - t0   # SB value; BB value = -(that)


for nd in nodes:
    for k in nd.kids:
        if k.term:
            k.M = term_mats(k)


def strat(nd):
    r = np.maximum(nd.reg, 0)
    s = r.sum(1, keepdims=True)
    na = r.shape[1]
    return np.where(s > 0, r / np.where(s > 0, s, 1), 1.0 / na)


def cfr(nd, rs, rb, it):
    """returns (vSB[i], vBB[j]) counterfactual values."""
    if nd.term:
        M = nd.M
        if np.isscalar(M):
            vs = M * (W @ rb)
            vb = -M * (W.T @ rs)
        else:
            vs = (M * W) @ rb
            vb = -((M * W).T @ rs)
        return vs, vb
    s = strat(nd)
    na = len(nd.kids)
    vs_k, vb_k = [], []
    for a in range(na):
        if nd.player == 0:
            vs, vb = cfr(nd.kids[a], rs * s[:, a], rb, it)
        else:
            vs, vb = cfr(nd.kids[a], rs, rb * s[:, a], it)
        vs_k.append(vs); vb_k.append(vb)
    if nd.player == 0:
        V = np.stack(vs_k, 1)
        node_v = (V * s).sum(1)
        nd.reg = np.maximum(nd.reg + V - node_v[:, None], 0)
        nd.ssum += it * rs[:, None] * s
        return node_v, sum(vb_k)
    else:
        V = np.stack(vb_k, 1)
        node_v = (V * s).sum(1)
        nd.reg = np.maximum(nd.reg + V - node_v[:, None], 0)
        nd.ssum += it * rb[:, None] * s
        return sum(vs_k), node_v


ones = np.ones(N)
wsum = W.sum(1)
for it in range(1, 4001):
    vs, vb = cfr(root, ones, ones, it)
    if it % 1000 == 0:
        print(it, "SB EV bb/hand", (vs.sum() / W.sum()) / 100)

# best-response check: exploitability
def avg(nd):
    s = nd.ssum.sum(1, keepdims=True)
    return np.where(s > 0, nd.ssum / np.where(s > 0, s, 1), 1.0 / nd.ssum.shape[1])


def br(nd, rs, rb, who):
    if nd.term:
        M = nd.M
        if np.isscalar(M):
            return (M * (W @ rb)) if who == 0 else (-M * (W.T @ rs))
        return ((M * W) @ rb) if who == 0 else (-((M * W).T @ rs))
    s = avg(nd)
    vals = []
    for a in range(len(nd.kids)):
        if nd.player == 0:
            vals.append(br(nd.kids[a], rs * (s[:, a] if who != 0 else 1), rb, who) if who != 0 else br(nd.kids[a], rs, rb, who))
        else:
            vals.append(br(nd.kids[a], rs, rb * s[:, a], who) if who != 1 else br(nd.kids[a], rs, rb, who))
    V = np.stack(vals, 1)
    if nd.player == who:
        return V.max(1)
    if who == 0:
        return V.sum(1)
    return V.sum(1)


# note: when the non-BR player acts, children values already include his strategy via reach
def br2(nd, rs, rb, who):
    if nd.term:
        M = nd.M
        if np.isscalar(M):
            return (M * (W @ rb)) if who == 0 else (-M * (W.T @ rs))
        return ((M * W) @ rb) if who == 0 else (-((M * W).T @ rs))
    s = avg(nd)
    vals = []
    for a in range(len(nd.kids)):
        if nd.player == who:
            vals.append(br2(nd.kids[a], rs, rb, who))
        elif nd.player == 0:
            vals.append(br2(nd.kids[a], rs * s[:, a], rb, who))
        else:
            vals.append(br2(nd.kids[a], rs, rb * s[:, a], who))
    V = np.stack(vals, 1)
    return V.max(1) if nd.player == who else V.sum(1)


b0 = br2(root, ones, ones, 0).sum() / W.sum() / 100
b1 = br2(root, ones, ones, 1).sum() / W.sum() / 100
print("BR SB %.4f  BR BB %.4f  exploitability(bb/hand, sum) %.4f" % (b0, b1, b0 + b1))

with open("/home/claude/poker-lab/arena/work/g1-solver/preflop_table.py", "w") as f:
    f.write("PF = {\n")
    for nd in nodes:
        a = avg(nd)
        f.write(" %r: (%r, [%s]),\n" % (nd.hist, nd.labels,
                ",".join("(" + ",".join("%d" % round(x * 100) for x in row) + ")" for row in a)))
    f.write("}\n")

# summary
from pokerlab.cards import class_name
r = avg(root)
print("root labels", root.labels)
print("SB freq", (r * wsum[:, None]).sum(0) / wsum.sum())
for nd in nodes:
    if nd.hist in ("l", "r250", "r400", "r200", "r300", "r350"):
        a = avg(nd)
        print(nd.hist, nd.labels, np.round((a * wsum[:, None]).sum(0) / wsum.sum(), 3))
