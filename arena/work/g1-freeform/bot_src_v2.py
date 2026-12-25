"""g1-freeform: range-tracking, frequency-learning exploitative bot for Ante Up.

Idea: keep a Bayesian-style range for the opponent (169 classes preflop, 1326 combos
postflop). Each opponent action narrows the range by matching the frequency with which
THIS opponent takes that action in that spot (learned online, with priors): aggressive
actions keep the top share of the range, calls keep the middle band, checks the bottom,
blended with a learned 'noise' share beta (estimated from showdowns) so random players are
not over-read. Every decision is an EV comparison of check/call/fold and a few bet sizes,
using equity vs the range (exact matrix preflop, exact on the river, Monte Carlo on
flop/turn) and the opponent's learned fold/call/raise frequencies for that spot.
"""
import math
import random

import numpy as np

from pokerlab.engine import Action
from pokerlab.cards import eval_hand, hand_class
from pokerlab.lab.api import preflop_percentile

EQHEX = "@@EQHEX@@"

STACK = 3000
ALLPOT = 6000.0


def _tables():
    q = np.frombuffer(bytes.fromhex(EQHEX), dtype=np.uint8).astype(np.float64) / 255.0
    U = np.zeros((169, 169))
    iu = np.triu_indices(169)
    U[iu] = q
    E = U.copy()
    il = np.tril_indices(169, -1)
    E[il] = (1.0 - U.T)[il]
    np.fill_diagonal(E, 0.5)
    combos = [(a, b) for a in range(52) for b in range(a + 1, 52)]
    C0 = np.array([c[0] for c in combos], dtype=np.int64)
    C1 = np.array([c[1] for c in combos], dtype=np.int64)
    CLS = np.array([hand_class(a, b) for a, b in combos], dtype=np.int64)
    idx = np.full((52, 52), -1, dtype=np.int64)
    for k, (a, b) in enumerate(combos):
        idx[a, b] = k
        idx[b, a] = k
    M = np.zeros((1326, 52))
    M[np.arange(1326), C0] = 1.0
    M[np.arange(1326), C1] = 1.0
    compat = (M @ M.T) < 0.5
    A = np.zeros((1326, 169))
    A[np.arange(1326), CLS] = 1.0
    W = A.T @ compat.astype(np.float64) @ A
    ncomb = A.sum(0)
    pct = np.zeros(169)
    for k, (a, b) in enumerate(combos):
        pct[CLS[k]] = preflop_percentile((a, b))
    pop = np.array([bin(i).count("1") for i in range(8192)], dtype=np.int64)
    return E, W, C0, C1, CLS, idx, ncomb, pct, pop


EQ, WM, C0, C1, CLS, CIDX, NCOMB, PCT, POP = _tables()
UCLS = 1.0 - PCT
S0, S1 = C0 & 3, C1 & 3
R0, R1 = C0 >> 2, C1 >> 2
WINDOWS = [0x1F << i for i in range(9)] + [(1 << 12) | 0xF]
KIND_IX = {"bet": 0, "raise": 0, "call": 1, "check": 1, "fold": 2}

PRIORS = {
    "sbf": (0.5, 0.2, 0.3), "bbl": (0.3, 0.7, 0.0),
    ("pf", 1, 1): (0.12, 0.5, 0.38), ("pf", 1, 0): (0.12, 0.5, 0.38),
    ("pf", 2, 0): (0.08, 0.4, 0.52), ("pf", 2, 1): (0.08, 0.4, 0.52),
    ("pf", 3, 0): (0.1, 0.45, 0.45), ("pf", 3, 1): (0.1, 0.45, 0.45),
}
PRIOR_N = 6.0


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def band(q, lo, hi, tau=0.04):
    out = np.ones_like(q)
    if lo is not None and lo > 0.0:
        out = out * _sig((q - lo) / tau)
    if hi is not None and hi < 1.0:
        out = out * (1.0 - _sig((q - hi) / tau))
    return out


def wcdf(u, mass):
    tot = mass.sum()
    if tot <= 0:
        return np.full(len(u), 0.5)
    order = np.argsort(u, kind="stable")
    m = mass[order]
    cw = np.cumsum(m)
    q = np.empty(len(u))
    q[order] = (cw - 0.5 * m) / tot
    return q


def replay(hist):
    """Annotate each action with its context key and the action index."""
    c = [50, 100]
    tot = [100, 150]
    st = 0
    nr = 0          # bets/raises this street (preflop: raises beyond the blind)
    out = []
    first = True
    ag = [0, 0]
    for (s, seat, kind, amt) in hist:
        if s != st:
            st = s
            c = [0, 0]
            nr = 0
        other = 1 - seat
        to_call = c[other] - c[seat]
        pot = tot[0] + tot[1]
        if st == 0:
            if first:
                key = "sbf"
            elif to_call == 0 and nr == 0:
                key = "bbl"
            else:
                key = ("pf", min(max(nr, 1), 3), seat)
        else:
            if to_call == 0:
                key = ("open", st)
            elif nr <= 1:
                p0 = pot - to_call
                key = ("f", st, 1, 0 if to_call < 0.6 * max(p0, 1) else 1, min(ag[other], 3))
            else:
                key = ("f", st, 2, min(ag[other], 3))
        out.append((s, seat, kind, key, to_call))
        first = False
        if kind == "call":
            pay = to_call
            c[seat] += pay
            tot[seat] += pay
        elif kind in ("bet", "raise"):
            pay = amt - c[seat]
            c[seat] = amt
            tot[seat] += pay
            nr += 1
            ag[seat] += 1
    return out


class Bot:
    name = "g1-freeform"

    def __init__(self):
        self.stats = {}
        self.rng = random.Random(12345)
        self.nrng = np.random.default_rng(54321)
        self.out_n = 10.0     # showdown-based noise estimate (prior)
        self.out_o = 1.5
        self.out_lo = 6.0
        self.hand = None

    # ---------------- opponent statistics ----------------
    def freq(self, key):
        if isinstance(key, tuple) and key[0] == "f":
            coarse = self.freq0(key[:-1])
            cnt = self.stats.get(key)
            a = coarse * 4.0
            if cnt is not None:
                a = a + cnt
            return a / a.sum()
        return self.freq0(key)

    def freq0(self, key):
        if key in PRIORS:
            pr = PRIORS[key]
        elif isinstance(key, tuple) and key[0] == "open":
            pr = (0.45, 0.55, 0.0)
        elif isinstance(key, tuple) and key[0] == "f" and key[2] == 1:
            pr = (0.1, 0.5, 0.4)
        else:
            pr = (0.08, 0.4, 0.52)
        cnt = self.stats.get(key)
        a = np.array(pr) * PRIOR_N
        if cnt is not None:
            a = a + cnt
        return a / a.sum()

    def beta(self):
        o = self.out_o / self.out_n
        lo = self.out_lo / self.out_n
        b = o * (1 - lo) / max(lo * (1 - o), 1e-6)
        return float(min(max(b, 0.03), 0.85))

    # ---------------- per-hand state ----------------
    def new_hand(self, v):
        self.hand = v.hand_id
        self.seat = v.seat
        self.opp = 1 - v.seat
        self.wc = np.ones(169)
        self.wk = None
        self.done = 0
        self.scache = {}
        self.snaps = []

    def strengths(self, board):
        nb = len(board)
        if nb in self.scache:
            return self.scache[nb]
        h = self.hole
        used = set(board) | {h[0], h[1]}
        mask = np.ones(1326, dtype=bool)
        for cd in used:
            mask &= (C0 != cd) & (C1 != cd)
        li = np.nonzero(mask)[0]
        b = np.array(board, dtype=np.int64)
        ranks = np.zeros(1326, dtype=np.int64)
        c0l, c1l = C0[li], C1[li]
        rl = np.array([eval_hand(int(c0l[i]), int(c1l[i]), b) for i in range(len(li))],
                      dtype=np.int64)
        ranks[li] = rl
        srt = np.sort(rl)
        n = len(rl)
        u = np.zeros(1326)
        u[li] = (np.searchsorted(srt, rl, "left") + np.searchsorted(srt, rl, "right")) / (2.0 * n)
        if nb < 5:
            bs = [0, 0, 0, 0]
            bm = 0
            for cd in board:
                bs[cd & 3] += 1
                bm |= 1 << (cd >> 2)
            fd = np.zeros(1326, dtype=bool)
            for s in range(4):
                cnt = bs[s] + (S0 == s) + (S1 == s)
                fd |= (cnt == 4) & ((S0 == s) | (S1 == s))
            m = bm | (1 << R0) | (1 << R1)
            sd = np.zeros(1326, dtype=np.int64)
            for w in WINDOWS:
                pc = POP[m & w]
                sd += ((pc == 4) & (pc > POP[bm & w])).astype(np.int64)
            bonus = 0.22 * fd + 0.07 * np.minimum(sd, 2)
            if nb == 4:
                bonus = bonus * 0.6
            u = u + bonus * (1.0 - u)
        res = (mask, ranks, u)
        self.scache[nb] = res
        return res

    def ensure_combo(self, board):
        if self.wk is None:
            h = self.hole
            wk = self.wc[CLS].copy()
            for cd in (h[0], h[1]):
                wk[(C0 == cd) | (C1 == cd)] = 0.0
            self.wk = wk
        mask, _, _ = self.strengths(board)
        self.wk = self.wk * mask
        if self.wk.sum() <= 1e-12:
            self.wk = mask.astype(np.float64)

    def narrow(self, street, kind, key, board):
        f = self.freq(key)
        a, p, fo = f
        ix = KIND_IX[kind]
        if ix == 2:
            return
        if key == "sbf":
            lo, hi = ((1 - a), None) if ix == 0 else (fo, 1 - a)
        elif key == "bbl" or (isinstance(key, tuple) and key[0] == "open"):
            lo, hi = ((1 - a), None) if ix == 0 else (None, 1 - a)
        else:
            lo, hi = ((1 - a), None) if ix == 0 else (fo, 1 - a)
        bt = self.beta()
        if street == 0:
            mass = self.wc * NCOMB
            q = wcdf(UCLS, mass)
            self.wc = self.wc * (bt + (1 - bt) * band(q, lo, hi))
            if ix == 0:
                self.snaps.append((0, q, lo))
        else:
            self.ensure_combo(board)
            _, _, u = self.strengths(board)
            q = wcdf(u, self.wk)
            nw = self.wk * (bt + (1 - bt) * band(q, lo, hi))
            if nw.sum() > 1e-12:
                self.wk = nw
            if ix == 0:
                self.snaps.append((1, q, lo))

    def sync(self, v):
        ann = replay(v.history)
        for i in range(self.done, len(ann)):
            s, seat, kind, key, _ = ann[i]
            if seat == self.opp:
                board = v.board[:[0, 3, 4, 5][s]]
                self.narrow(s, kind, key, board)
        self.done = len(ann)
        return ann

    # ---------------- equity ----------------
    def pf_eq(self, wvec):
        i = hand_class(self.hole[0], self.hole[1])
        m = wvec * WM[i]
        t = m.sum()
        if t <= 1e-12:
            return 0.5
        return float((m * EQ[i]).sum() / t)

    def post_samples(self, board):
        """Returns (win array, combo index array) for MC or exact river."""
        mask, ranks, u = self.strengths(board)
        nb = len(board)
        h = self.hole
        if nb == 5:
            me = eval_hand(h[0], h[1], np.array(board, dtype=np.int64))
            li = np.nonzero(mask)[0]
            win = (ranks[li] < me) * 1.0 + (ranks[li] == me) * 0.5
            return win, li, True
        w = self.wk
        p = w / w.sum()
        N = 170
        ids = self.nrng.choice(1326, size=N, p=p)
        used = set(board) | {h[0], h[1]}
        deck = [c for c in range(52) if c not in used]
        need = 5 - nb
        full = np.empty(5, dtype=np.int64)
        for i in range(nb):
            full[i] = board[i]
        win = np.empty(N)
        rs = self.rng.sample
        for j in range(N):
            k = ids[j]
            a, b = int(C0[k]), int(C1[k])
            got = 0
            for cd in rs(deck, need + 2):
                if cd != a and cd != b:
                    full[nb + got] = cd
                    got += 1
                    if got == need:
                        break
            r1 = eval_hand(h[0], h[1], full)
            r2 = eval_hand(a, b, full)
            win[j] = 1.0 if r1 > r2 else (0.5 if r1 == r2 else 0.0)
        return win, ids, False

    # ---------------- decision ----------------
    @staticmethod
    def eta(E, ip, pot_final, behind, river):
        if river or behind <= 0.5 * pot_final:
            return 1.0
        return (0.92 + 0.16 * E) if ip else (0.74 + 0.28 * E)

    def act(self, v):
        if self.hand != v.hand_id:
            self.new_hand(v)
        self.hole = v.hole
        self.sync(v)
        me, op = v.seat, 1 - v.seat
        P = v.pot
        my_total = STACK - v.stacks[me]
        behind = min(v.stacks[me], v.stacks[op] + v.to_call)
        c_me, c_op = v.committed[me], v.committed[op]
        ip = (me == 0)
        street = v.street
        river = street == 3
        allin_add = STACK - my_total
        my_ag = sum(1 for x in v.history if x[1] == me and x[2] in ("bet", "raise"))

        if street == 0:
            mass = self.wc * NCOMB
            q = wcdf(UCLS, mass)

            def eqf(lo, hi):
                return self.pf_eq(self.wc * band(q, lo, hi))
            E = self.pf_eq(self.wc)
            ann = replay(v.history)
            nraises = sum(1 for x in v.history if x[2] == "raise")
            if not v.history:
                resp_key_raise = ("pf", 1, op)
            else:
                resp_key_raise = ("pf", min(nraises + 1, 3), op)
        else:
            self.ensure_combo(v.board)
            _, _, u = self.strengths(v.board)
            q = wcdf(u, self.wk)
            win, ids, exact = self.post_samples(v.board)
            qs = q[ids]
            base_w = self.wk[ids] if exact else np.ones(len(ids))

            def eqf(lo, hi):
                g = base_w * band(qs, lo, hi)
                t = g.sum()
                if t <= 1e-9:
                    return float((win * base_w).sum() / max(base_w.sum(), 1e-9))
                return float((win * g).sum() / t)
            E = eqf(None, None)
            nr_street = sum(1 for x in v.history if x[0] == street and x[2] in ("bet", "raise"))

        options = []   # (ev, action)
        # passive options
        if v.to_call == 0:
            if street == 0 and me == 1:   # BB option after a limp
                pf = P
                options.append((E * self.eta(E, False, pf, behind, False) * pf, Action("c")))
            else:
                options.append((E * self.eta(E, ip, P, behind, river) * P, Action("c")))
        else:
            options.append((0.0, Action("f")))
            pf = P + v.to_call
            beh = behind - v.to_call
            if street == 0 and not v.history and me == 0:
                # SB limp: BB may iso-raise
                fr = self.freq("bbl")
                riso = fr[0]
                e_iso = eqf(1 - riso, None)
                e_chk = eqf(None, 1 - riso)
                iso_branch = max(-50.0, e_iso * self.eta(e_iso, True, 800, 2650, False) * 800 - 300)
                ev_limp = riso * iso_branch + (1 - riso) * (
                    e_chk * self.eta(e_chk, True, 300, 2850, False) * 300 - 50)
                options.append((ev_limp, Action("c")))
            else:
                options.append((E * self.eta(E, ip, pf, beh, river) * pf - v.to_call, Action("c")))

        # aggressive options
        if v.can_raise:
            if street == 0:
                key = resp_key_raise
                if not v.history:
                    targets = [200, 300, v.max_raise_to]
                elif v.to_call == 0:
                    targets = [300, v.max_raise_to]
                else:
                    pac = P + v.to_call
                    targets = [int(c_op + 0.6 * pac), v.max_raise_to]
            else:
                if v.to_call == 0:
                    targets = [int(0.5 * P), int(P)]
                else:
                    pac = P + v.to_call
                    targets = [int(c_op + 0.6 * pac), v.max_raise_to]
            seen = set()
            for X in targets:
                X = int(min(max(X, v.min_raise_to), v.max_raise_to))
                if X in seen:
                    continue
                seen.add(X)
                added = X - c_me
                if street > 0:
                    if v.to_call == 0:
                        key = ("f", street, 1, 0 if X < 0.6 * P else 1, min(my_ag + 1, 3))
                    else:
                        key = ("f", street, 2, min(my_ag + 1, 3))
                R, C, F = self.freq(key)
                ec = eqf(F, 1 - R)
                er = eqf(1 - R, None)
                pot_final = P + added + (X - c_op)
                beh2 = behind - added
                ev = (F * P + C * (ec * self.eta(ec, ip, pot_final, beh2, river) * pot_final - added)
                      + R * max(-added, er * ALLPOT - allin_add))
                options.append((ev, Action("r", X)))

        self.last = options
        best = max(options, key=lambda t: t[0])
        return best[1]

    def hand_over(self, rec, seat):
        opp = 1 - seat
        hist = [(a["street"], a["seat"], a["kind"], a.get("amount", 0)) for a in rec.actions
                if "seat" in a and a.get("kind") in KIND_IX]
        for (s, st_seat, kind, key, _) in replay(hist):
            if st_seat != opp:
                continue
            keys = [key, key[:-1]] if (isinstance(key, tuple) and key[0] == "f") else [key]
            for kk in keys:
                cnt = self.stats.get(kk)
                if cnt is None:
                    cnt = np.zeros(3)
                    self.stats[kk] = cnt
                cnt[KIND_IX[kind]] += 1
        if rec.showdown and rec.holes[opp] is not None and self.hand == rec.hand_id:
            a, b = rec.holes[opp]
            for (lvl, q, lo) in self.snaps:
                i = hand_class(a, b) if lvl == 0 else CIDX[a, b]
                self.out_n += 1
                self.out_lo += lo
                if q[i] < lo - 0.03:
                    self.out_o += 1
