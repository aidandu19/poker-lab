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
TAU = 0.035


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
        self.T = {}
        self.rng = random.Random(12345)
        self.nrng = np.random.default_rng(54321)
        # showdown-based noise estimate, separately preflop [0] and postflop [1]
        self.out_n = [10.0, 10.0]
        self.out_o = [0.1, 0.8]
        self.out_lo = [6.0, 6.0]
        self.hand = None

    # ---------------- opponent model: absolute strength thresholds ----------------
    # Each spot (key) has two thresholds on absolute hand strength u (0..1):
    # below lo the opponent folds (or checks), above hi it bets/raises, between it calls.
    # Thresholds are fitted online by stochastic approximation so that the predicted
    # action frequencies, given the range we hold for the opponent at that moment,
    # match what the opponent actually does.
    def prior_T(self, key):
        if key == "sbf":
            return [0.3, 0.55]
        if key == "bbl":
            return [0.0, 0.7]
        if key[0] == "pf":
            return {1: [0.4, 0.88], 2: [0.85, 0.95], 3: [0.9, 0.97]}[key[1]]
        if key[0] == "open":
            return [0.0, 0.55]
        if key[0] == "f":
            if key[2] == 1:
                return [0.4 + 0.05 * key[3], 0.9]
            return [0.65, 0.95]
        return [0.5, 0.9]

    def getT(self, key):
        t = self.T.get(key)
        if t is None:
            if key[0] == "f" and len(key) >= 4 + (key[2] == 1):
                base = self.getT(key[:-1])
                t = [base[0], base[1], 0.0]
            else:
                pt = self.prior_T(key)
                t = [pt[0], pt[1], 0.0]
            self.T[key] = t
        return t

    @staticmethod
    def no_fold(key):
        return key == "bbl" or key[0] == "open"

    def probs(self, key, u, w):
        """Predicted (raise, call, fold) frequencies for range weights w over strengths u."""
        lo, hi, _ = self.getT(key)
        tot = w.sum()
        if tot <= 1e-12:
            return 0.0, 1.0, 0.0
        pr = float((w * _sig((u - hi) / TAU)).sum() / tot)
        pf = 0.0 if self.no_fold(key) else float((w * (1.0 - _sig((u - lo) / TAU))).sum() / tot)
        bt = self.beta(0 if key == "sbf" or key == "bbl" or key[0] == "pf" else 1)
        pr = (1 - bt) * pr + bt * 0.25
        pf = (1 - bt) * pf + (0.0 if self.no_fold(key) else bt * 0.3)
        pc = max(1.0 - pr - pf, 0.0)
        return pr, pc, pf

    def learn(self, key, ix, u, w):
        keys = [key]
        if key[0] == "f" and len(key) >= 4 + (key[2] == 1):
            keys.append(key[:-1])
        for kk in keys:
            t = self.getT(kk)
            pr, pc, pf = self.probs(kk, u, w)
            lr = max(0.015, 0.12 / (1.0 + t[2] / 10.0) ** 0.7)
            t[1] -= lr * ((ix == 0) - pr)
            if not self.no_fold(kk):
                t[0] += lr * ((ix == 2) - pf)
            t[1] = min(max(t[1], 0.02), 0.995)
            t[0] = min(max(t[0], 0.0), t[1])
            t[2] += 1.0

    def beta(self, lvl=1):
        o = self.out_o[lvl] / self.out_n[lvl]
        lo = self.out_lo[lvl] / self.out_n[lvl]
        b = o * (1 - lo) / max(lo * (1 - o), 1e-6)
        return float(min(max(b, 0.01), 0.85))

    # ---------------- per-hand state ----------------
    def new_hand(self, v):
        self.hand = v.hand_id
        self.hole = v.hole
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
        ix = KIND_IX[kind]
        if street == 0:
            u, w = UCLS, self.wc * NCOMB
        else:
            self.ensure_combo(board)
            u, w = self.strengths(board)[2], self.wk
        self.learn(key, ix, u, w)
        if ix == 2:
            return
        lo, hi, _ = self.getT(key)
        if ix == 0:
            blo, bhi = hi, None
        elif self.no_fold(key):
            blo, bhi = None, hi
        else:
            blo, bhi = lo, hi
        bt = self.beta(0 if street == 0 else 1)
        m = bt + (1 - bt) * band(u, blo, bhi, TAU if street else 0.02)
        if street == 0:
            self.wc = self.wc * m
        else:
            nw = self.wk * m
            if nw.sum() > 1e-12:
                self.wk = nw
        if ix == 0:
            self.snaps.append((0 if street == 0 else 1, u, hi))

    def sync_hist(self, hist, board_full):
        ann = replay(hist)
        for i in range(self.done, len(ann)):
            s, seat, kind, key, _ = ann[i]
            if seat == self.opp:
                self.narrow(s, kind, key, tuple(board_full[:[0, 3, 4, 5][s]]))
        self.done = len(ann)
        return ann

    def sync(self, v):
        return self.sync_hist(v.history, v.board)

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
            u_all, w_all = UCLS, self.wc * NCOMB

            def eqw(g):
                return self.pf_eq(self.wc * g)
            ug = UCLS
            E = self.pf_eq(self.wc)
            nraises = sum(1 for x in v.history if x[2] == "raise")
            if not v.history:
                resp_key_raise = ("pf", 1, op)
            else:
                resp_key_raise = ("pf", min(nraises + 1, 3), op)
        else:
            self.ensure_combo(v.board)
            u_all = self.strengths(v.board)[2]
            w_all = self.wk
            win, ids, exact = self.post_samples(v.board)
            ug = u_all[ids]
            base_w = self.wk[ids] if exact else np.ones(len(ids))
            bw_sum = max(base_w.sum(), 1e-9)

            def eqw(g):
                gg = base_w * g
                t = gg.sum()
                if t <= 1e-9 * bw_sum:
                    return float((win * base_w).sum() / bw_sum)
                return float((win * gg).sum() / t)
            E = eqw(1.0)
        bt = self.beta(0 if street == 0 else 1)

        def resp(key):
            lo, hi, _ = self.getT(key)
            R, C, F = self.probs(key, u_all, w_all)
            gr = (1 - bt) * _sig((ug - hi) / TAU) + bt
            gc = (1 - bt) * band(ug, None if self.no_fold(key) else lo, hi, TAU) + bt
            return R, C, F, eqw(gc), eqw(gr)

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
                riso, _, _, e_chk, e_iso = resp("bbl")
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
                R, C, F, ec, er = resp(key)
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
        if self.hand != rec.hand_id:
            self.hand = rec.hand_id
            self.seat = seat
            self.opp = opp
            self.hole = rec.holes[seat]
            self.wc = np.ones(169)
            self.wk = None
            self.done = 0
            self.scache = {}
            self.snaps = []
        hist = [(a["street"], a["seat"], a["kind"], a.get("amount", 0)) for a in rec.actions
                if "seat" in a and a.get("kind") in KIND_IX]
        self.sync_hist(hist, rec.board)
        if rec.showdown and rec.holes[opp] is not None:
            a, b = rec.holes[opp]
            for (lvl, uu, lo) in self.snaps:
                i = hand_class(a, b) if lvl == 0 else CIDX[a, b]
                self.out_n[lvl] += 1
                self.out_lo[lvl] += lo
                if uu[i] < lo - 0.03:
                    self.out_o[lvl] += 1
