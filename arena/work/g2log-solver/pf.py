"""Postflop best-response solver against fixed opponent policies (styles field models).

Our infoset = (abstract action history key, our EVR bucket on current street).
Opponent policy = known parametric rule on its own EVR (smoothed for MC noise).
Exact best response computed on sampled deals by backward induction, iterated
a few times because our infosets have imperfect recall of earlier buckets.
"""
import math
import numpy as np


def ndtr(x):
    return 1.0 / (1.0 + np.exp(-1.702 * np.clip(x, -40, 40)))

STACK = 3000
BB = 100
NB = 12
HALF_RAISE = 2
RAISE_SIZES = ((0.25, "z"), (0.5, "y"))
BET_SIZES = ((0.12, "m"), (0.33, "t"), (0.6, "h"), (1.0, "p"))

STY = {  # value_thr, raise_thr, call_margin, bet_frac, cbet, bluff, bluff_raise, respect
    "nit": (0.70, 0.88, 0.10, 0.6, 0.35, 0.05, 0.0, 0.09),
    "tag": (0.64, 0.83, 0.04, 0.66, 0.62, 0.22, 0.04, 0.06),
    "lag": (0.60, 0.78, 0.02, 0.75, 0.78, 0.38, 0.10, 0.04),
    "station": (0.75, 0.92, -0.12, 0.5, 0.25, 0.05, 0.0, 0.02),
    "maniac": (0.55, 0.70, 0.0, 1.2, 0.92, 0.6, 0.22, 0.02),
}


class Node:
    __slots__ = ("street", "c", "t", "last", "actor", "acted", "nr", "aggr", "key")

    def copy(self):
        n = Node()
        n.street, n.c, n.t, n.last, n.actor = self.street, list(self.c), list(self.t), self.last, self.actor
        n.acted, n.nr, n.aggr, n.key = list(self.acted), self.nr, self.aggr, self.key
        return n


def legal(n):
    me, ot = n.actor, 1 - n.actor
    to_call = n.c[ot] - n.c[me]
    st_me, st_ot = STACK - n.t[me], STACK - n.t[ot]
    max_to = n.c[me] + st_me
    can = st_ot > 0 and max_to > n.c[ot]
    if can:
        max_to = min(max_to, n.c[ot] + st_ot)
        max_to = min(max_to, n.c[ot] + n.t[0] + n.t[1] + to_call)
        min_to = min(n.c[ot] + n.last, max_to)
    else:
        min_to = max_to = 0
    return to_call, can, min_to, max_to


def apply(n, kind, amt=0, label=""):
    """kind: f, c, r. returns new node (or ('fold', who) / ('sd',) markers)."""
    m = n.copy()
    me, ot = n.actor, 1 - n.actor
    to_call, can, mn, mx = legal(n)
    m.key = n.key + label
    if kind == "f":
        return ("fold", me, m)
    if kind == "c":
        pay = min(to_call, STACK - n.t[me])
        m.c[me] += pay; m.t[me] += pay
    else:
        a = int(max(mn, min(amt, mx)))
        pay = a - n.c[me]
        if a - n.c[ot] >= m.last:
            m.last = a - n.c[ot]
        m.c[me] = a; m.t[me] += pay
        m.acted = [False, False]
        m.nr += 1
        if me == 0:
            m.aggr += 1
    m.acted[me] = True
    m.actor = ot
    if m.acted[ot] and m.c[0] == m.c[1]:
        # street over
        if m.street == 3 or STACK - m.t[0] == 0 or STACK - m.t[1] == 0:
            return ("sd", None, m)
        m.street += 1
        m.c = [0, 0]; m.last = BB; m.acted = [False, False]; m.nr = 0
        m.actor = m.first
        m.key += "/"
        return ("node", None, m)
    if STACK - m.t[m.actor] == 0:  # actor all-in already (cannot act) -> showdown
        return ("sd", None, m)
    return ("node", None, m)


class Model:
    """Opponent policy. probs(n, e_adj_base) -> list of (kind, amt, label, prob_vec)."""

    def __init__(self, name):
        self.name = name

    def opts(self, n, e):
        to_call, can, mn, mx = legal(n)
        pot = n.t[0] + n.t[1]
        nm = self.name
        if nm in STY:
            vt, rt, cm, bf, cb, bl, br, rs = STY[nm]
            adj = e - rs * n.aggr
            sd = 0.035 if n.street < 3 else 0.03
            if to_call == 0:
                pv = ndtr((adj - vt) / sd)
                freq = cb if n.street == 1 else bl
                pb = pv + (1 - pv) * freq
                if not can:
                    return [("c", 0, "k", np.ones_like(e))]
                return [("c", 0, "k", 1 - pb), ("r", pot * bf, "b", pb)]
            po = to_call / (pot + to_call)
            pr = ndtr((adj - rt) / sd)
            pc_all = ndtr((adj - po - cm) / sd)
            pcall = np.maximum(pc_all - pr, 0)
            pbr = (1 - pc_all) * br
            praise = pr + pbr
            pf = 1 - pcall - praise
            if not can:
                return [("f", 0, "f", pf), ("c", 0, "c", pcall + praise)]
            return [("f", 0, "f", pf), ("c", 0, "c", pcall), ("r", n.c[0] * 3, "r", praise)]
        if nm == "potodds":
            sd = 0.035
            pr = ndtr((e - 0.7) / sd)
            if to_call == 0:
                if not can:
                    return [("c", 0, "k", np.ones_like(e))]
                return [("c", 0, "k", 1 - pr), ("r", n.c[0] + 0.75 * pot, "b", pr)]
            po = to_call / (pot + to_call)
            pc = ndtr((e - po) / sd)
            if not can:
                return [("f", 0, "f", 1 - pc), ("c", 0, "c", pc)]
            return [("f", 0, "f", 1 - pc), ("c", 0, "c", np.maximum(pc - pr, 0)),
                    ("r", n.c[0] + 0.75 * (pot + to_call), "r", pr)]
        if nm == "solver":
            import json
            if not hasattr(Model, "SP"):
                raw = json.load(open("solverpost.json"))
                Model.SP = {}
                for k, tab in raw.items():
                    a = np.array(tab, float)
                    for j in range(3):
                        col = a[:, j]
                        ok = ~np.isnan(col)
                        a[:, j] = np.interp(np.arange(10), np.where(ok)[0], col[ok])
                    Model.SP[k] = a
            opp_ip = Node.first == 0
            centers = np.arange(10) * 0.1 + 0.05
            if to_call == 0:
                tab = Model.SP["%s_%d" % ("ip_chk" if opp_ip else "oop_first", n.street)]
                pb = np.interp(e, centers, tab[:, 2])
                if not can:
                    return [("c", 0, "k", np.ones_like(e))]
                return [("c", 0, "k", 1 - pb), ("r", 0.6 * pot, "b", pb)]
            tab = Model.SP["%s_%d" % ("ip_bet" if opp_ip else "oop_bet", n.street)]
            po = to_call / (pot + to_call)
            ee = e - (po - 0.273)
            pfold = np.clip(np.interp(ee, centers, tab[:, 0]), 0, 1)
            praise = np.clip(np.interp(ee, centers, tab[:, 2]), 0, 1 - pfold)
            pcall = 1 - pfold - praise
            if not can:
                return [("f", 0, "f", pfold), ("c", 0, "c", pcall + praise)]
            return [("f", 0, "f", pfold), ("c", 0, "c", pcall), ("r", n.c[0] + 0.75 * (pot + to_call), "r", praise)]
        if nm == "random":
            one = np.ones_like(e)
            lab = "r" if to_call else "b"
            if can and n.nr < 3:
                mid = mn + 0.5 * (mx - mn)
                if to_call:
                    return [("f", 0, "f", 0.25 * one), ("c", 0, "c", 0.45 * one), ("r", mid, lab, 0.3 * one)]
                return [("c", 0, "k", 0.7 * one), ("r", mid, lab, 0.3 * one)]
            if to_call:
                return [("f", 0, "f", 0.4 * one), ("c", 0, "c", 0.6 * one)]
            return [("c", 0, "k", one)]
        raise ValueError(nm)


def our_opts(n):
    to_call, can, mn, mx = legal(n)
    pot = n.t[0] + n.t[1]
    out = []
    if to_call == 0:
        out.append(("c", 0, "k"))
        if can:
            seen = set()
            for frac, lab in BET_SIZES:
                a = int(max(mn, min(frac * pot, mx)))
                if a not in seen:
                    seen.add(a)
                    out.append(("r", a, lab))
    else:
        out.append(("f", 0, "f"))
        out.append(("c", 0, "c"))
        if can and n.nr < 4:
            if HALF_RAISE:
                seen = set()
                for fr, lab in RAISE_SIZES:
                    hr = int(max(mn, min(n.c[1] + fr * (pot + to_call), mx)))
                    if hr < mx and hr not in seen:
                        seen.add(hr)
                        out.append(("r", hr, lab))
            out.append(("r", mx, "x"))
    return out


class Solver:
    def __init__(self, model, E_us, E_op, SD, edges):
        self.model = model
        self.Eu, self.Eo, self.SD = E_us, E_op, SD  # (n,3) arrays
        self.B = np.stack([np.searchsorted(edges[s], E_us[:, s]) for s in range(3)], 1)
        self.strat = {}
        self.new = {}
        self.wsum = {}
        self.labels = {}

    def terminal(self, kind, who, m):
        t0, t1 = m.t  # we are player 0 in tree coords
        if kind == "fold":
            return np.full(len(self.SD), float(t1 if who == 1 else -t0))
        sd = self.SD
        return np.where(sd > 0, t1, np.where(sd < 0, -t0, (t1 - t0) / 2.0)).astype(float)

    def rec(self, n, w, u):
        if u.sum() < 1e-9:
            return np.zeros_like(w)
        s = n.street - 1
        if n.actor == 0:
            opts = our_opts(n)
            b = self.B[:, s]
            prev = self.strat.get(n.key)
            vals = []
            for i, (k, a, lab) in enumerate(opts):
                if prev is None:
                    wc = w
                else:
                    wc = w * (prev[b] == i)
                res = apply(n, k, a, lab)
                vals.append(self.go(res, wc, u))
            V = np.stack(vals)  # (A, n)
            we = w + 0.002 * u
            score = np.zeros((len(opts), NB))
            for i in range(len(opts)):
                score[i] = np.bincount(b, weights=we * V[i], minlength=NB)
            ch = score.argmax(0)
            if getattr(self, 'fixed', None) is not None and n.key in self.fixed:
                ch = self.fixed[n.key]
            self.new[n.key] = ch
            self.labels[n.key] = ''.join(o[2] for o in opts)
            self.wsum[n.key] = np.bincount(b, weights=w, minlength=NB)
            return V[ch[b], np.arange(len(b))]
        e = self.Eo[:, s]
        tot = np.zeros_like(w)
        for (k, a, lab, p) in self.model.opts(n, e):
            res = apply(n, k, a, lab)
            tot += p * self.go(res, w * p, u * p)
        return tot

    def go(self, res, w, u):
        kind, who, m = res
        if kind == "node":
            return self.rec(m, w, u)
        return self.terminal(kind, who, m)

    def solve(self, root, iters=5):
        for it in range(iters):
            self.new = {}; self.wsum = {}
            w = getattr(self, 'init_w', None)
            w = np.ones(len(self.SD)) if w is None else w.copy()
            v = self.rec(root.copy(), w, w.copy())
            changed = sum(1 for k in self.new if k not in self.strat or (self.new[k] != self.strat[k]).any())
            self.strat = self.new
            ev = v.mean()
        return v, changed


def make_root(t_each, aggr, we_ip):
    n = Node()
    n.street = 1
    n.c = [0, 0]
    n.t = [t_each, t_each]
    n.last = BB
    n.actor = 0 if not we_ip else 1
    n.acted = [False, False]
    n.nr = 0
    n.aggr = aggr
    n.key = ""
    Node.first = n.actor
    return n
