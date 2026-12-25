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

TAU = 0.035
GRID = np.linspace(0.0, 1.0, 101)
TAU_PF = 0.02


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def band(q, lo, hi, tau=0.04):
    out = np.ones_like(q)
    if lo is not None and lo > 0.0:
        out = out * _sig((q - lo) / tau)
    if hi is not None and hi < 1.0:
        out = out * (1.0 - _sig((q - hi) / tau))
    return out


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
        self.S = {}
        self.Tc = {}
        self.cnt = {}
        self.rng = random.Random(12345)
        self.nrng = np.random.default_rng(54321)
        # noise-mode share: EM estimate from showdowns (prior 0.05 with weight 20)
        self.bn_sum = 1.0
        self.bn_n = 20.0
        self.hand = None

    # ---------------- opponent model ----------------
    # Honest mode: in each spot (key) the opponent folds/checks below threshold lo on
    # absolute hand strength u (0..1), bets/raises above hi, calls between. Thresholds are
    # fitted online (stochastic approximation) so predicted frequencies, given the range we
    # hold at that moment, match what it actually does. Noise mode: the opponent acts at its
    # base frequencies regardless of cards; its share is estimated from showdowns.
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

    @staticmethod
    def fine(key):
        return key[0] == "f" and len(key) >= 4 + (key[2] == 1)

    def stats_of(self, key):
        st = self.S.get(key)
        if st is None:
            st = [np.zeros(101), 0.0, 0.0, 0.0]   # sum of survival curves, n, n_agg, n_fold
            self.S[key] = st
        return st

    def getT(self, key):
        t = self.Tc.get(key)
        if t is not None:
            return t
        st = self.stats_of(key)
        if self.fine(key):
            cs = self.stats_of(key[:-1])
            if cs[1] > 0:
                k = 4.0 / cs[1]
                surv = st[0] + k * cs[0]
                n, na, nf = st[1] + 4.0, st[2] + k * cs[2], st[3] + k * cs[3]
            else:
                lo, hi = self.prior_T(key[:-1])
                surv = st[0] + 4.0 * (1.0 - GRID)
                n, na, nf = st[1] + 4.0, st[2] + 4.0 * (1 - hi), st[3] + 4.0 * lo
        else:
            lo, hi = self.prior_T(key)
            m0 = 4.0
            surv = st[0] + m0 * (1.0 - GRID)
            n, na, nf = st[1] + m0, st[2] + m0 * (1 - hi), st[3] + m0 * lo
        hi = self.solve(surv, na)
        lo = 0.0 if self.no_fold(key) else self.solve(n - surv, nf, increasing=True)
        lo = min(lo, hi)
        t = (lo, hi)
        self.Tc[key] = t
        return t

    @staticmethod
    def solve(curve, target, increasing=False):
        """Grid point where the curve crosses target (curve monotone)."""
        c = curve if increasing else -curve
        tg = target if increasing else -target
        j = int(np.searchsorted(c, tg))
        if j <= 0:
            return 0.0
        if j >= 101:
            return 1.0
        c0, c1 = c[j - 1], c[j]
        f = (tg - c0) / (c1 - c0) if c1 > c0 else 0.0
        return float(GRID[j - 1] + f * 0.01)

    @staticmethod
    def no_fold(key):
        return key == "bbl" or key[0] == "open"

    def base(self, key):
        c = self.cnt.get(key)
        if self.no_fold(key):
            a = np.array([1.0, 1.0, 0.0])
        else:
            a = np.array([1.0, 1.0, 1.0])
        if c is not None:
            a = a + c
        return a / a.sum()

    def beta(self):
        return min(max(self.bn_sum / self.bn_n, 0.005), 0.9)

    def honest_probs(self, key, u):
        lo, hi = self.getT(key)
        tau = TAU_PF if (key == "sbf" or key == "bbl" or key[0] == "pf") else TAU
        pr = _sig((u - hi) / tau)
        if self.no_fold(key):
            pf = np.zeros_like(u)
        else:
            pf = 1.0 - _sig((u - lo) / tau)
        pc = np.clip(1.0 - pr - pf, 0.0, 1.0)
        return pr, pc, pf

    def learn(self, key, ix, u, w):
        tot = w.sum()
        if tot <= 1e-300:
            return
        bins = np.minimum((u * 100).astype(np.int64), 99)
        h = np.bincount(bins, weights=w, minlength=100) / tot
        surv = np.concatenate((1.0 - np.concatenate(([0.0], np.cumsum(h)[:-1])), [0.0]))
        keys = [key, key[:-1]] if self.fine(key) else [key]
        for kk in keys:
            st = self.stats_of(kk)
            st[0] = st[0] + surv
            st[1] += 1.0
            if ix == 0:
                st[2] += 1.0
            elif ix == 2:
                st[3] += 1.0
        self.Tc = {}

    # ---------------- per-hand state ----------------
    def reset_hand(self, hand_id, seat, hole):
        self.hand = hand_id
        self.hole = hole
        self.seat = seat
        self.opp = 1 - seat
        self.wch = np.ones(169)
        self.wkh = None
        self.wkn = None
        b = self.beta()
        self.lh = math.log(1 - b)
        self.ln = math.log(b)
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
        if self.wkh is None:
            h = self.hole
            blk = np.ones(1326)
            for cd in (h[0], h[1]):
                blk[(C0 == cd) | (C1 == cd)] = 0.0
            self.wkh = self.wch[CLS] * blk
            self.wkn = blk
        mask = self.strengths(board)[0]
        self.wkh = self.wkh * mask
        self.wkn = self.wkn * mask
        if self.wkh.sum() <= 1e-12:
            self.wkh = self.wkn.copy()

    def pis(self):
        d = self.ln - self.lh
        pn = 1.0 / (1.0 + math.exp(-min(max(d, -50), 50)))
        return 1.0 - pn, pn

    def items(self, street):
        """(u, honest density, noise density) over classes (preflop) or combos."""
        if street == 0:
            mh = self.wch * NCOMB
            dh = self.wch / mh.sum()
            dn = np.ones(169) / 1326.0
            return UCLS, dh, dn
        u = self.scache[max(self.scache)][2]
        dh = self.wkh / max(self.wkh.sum(), 1e-300)
        dn = self.wkn / max(self.wkn.sum(), 1e-300)
        return u, dh, dn

    def narrow(self, street, kind, key, board):
        ix = KIND_IX[kind]
        if street == 0:
            u, wh = UCLS, self.wch * NCOMB
        else:
            self.ensure_combo(board)
            u, wh = self.strengths(board)[2], self.wkh
        self.learn(key, ix, u, wh)
        if ix == 2:
            return
        pr, pc, pf = self.honest_probs(key, u)
        b = pr if ix == 0 else pc
        k = float((wh * b).sum() / max(wh.sum(), 1e-300))
        bp = float(self.base(key)[ix])
        self.lh += math.log(max(k, 1e-12))
        self.ln += math.log(bp)
        if street == 0:
            nw = self.wch * b
            if nw.sum() > 1e-12:
                self.wch = nw
        else:
            nw = self.wkh * b
            if nw.sum() > 1e-12:
                self.wkh = nw
        self.snaps.append((street == 0, b, bp))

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
        if t <= 1e-300:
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
        w = self.weff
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
            self.reset_hand(v.hand_id, v.seat, v.hole)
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
        if street > 0:
            self.ensure_combo(v.board)
        u, dh, dn = self.items(street)
        ph, pn = self.pis()
        dhw, dnw = ph * dh, pn * dn
        weff = dhw + dnw
        self.weff = weff
        if street == 0:
            ug, gh, gn, gw = u, dhw, dnw, weff

            def eqw(g):
                return self.pf_eq(weff * g)
            E = self.pf_eq(weff)
            nraises = sum(1 for x in v.history if x[2] == "raise")
            resp_key_raise = ("pf", 1, op) if not v.history else ("pf", min(nraises + 1, 3), op)
        else:
            win, ids, exact = self.post_samples(v.board)
            ug, gh, gn = u[ids], dhw[ids], dnw[ids]
            gw = gh + gn
            base_w = weff[ids] if exact else np.ones(len(ids))
            bw_sum = max(base_w.sum(), 1e-300)

            def eqw(g):
                gg = base_w * g
                t = gg.sum()
                if t <= 1e-9 * bw_sum:
                    return float((win * base_w).sum() / bw_sum)
                return float((win * gg).sum() / t)
            E = eqw(1.0)
        gw = np.maximum(gw, 1e-300)
        mult = NCOMB if street == 0 else 1.0
        wsum = max((weff * mult).sum(), 1e-300)
        dn_sum = float((dn * mult).sum())

        def resp(key):
            hr, hc, hf = self.honest_probs(key, u)
            br, bc, bf = self.base(key)
            R = float((dhw * hr * mult).sum() / wsum + pn * br * dn_sum / wsum)
            F = float((dhw * hf * mult).sum() / wsum + pn * bf * dn_sum / wsum)
            C = max(1.0 - R - F, 0.0)
            sr, sc, sf = self.honest_probs(key, ug)
            g_c = (gh * sc + gn * bc) / gw
            g_r = (gh * sr + gn * br) / gw
            return R, C, F, eqw(g_c), eqw(g_r)

        options = []   # (ev, action)
        self.dbg = []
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
                if v.stacks[op] - (X - c_op) <= 0 or v.stacks[me] - added <= 0:
                    tot_c = C + R
                    if tot_c > 1e-9:
                        ec = (C * ec + R * er) / tot_c
                    C, R = tot_c, 0.0
                self.dbg.append((X, key, round(R, 3), round(C, 3), round(F, 3), round(ec, 3), round(er, 3), round(E, 3)))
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
            self.reset_hand(rec.hand_id, seat, rec.holes[seat])
        hist = [(a["street"], a["seat"], a["kind"], a.get("amount", 0)) for a in rec.actions
                if "seat" in a and a.get("kind") in KIND_IX]
        self.sync_hist(hist, rec.board)
        for (s, st_seat, kind, key, _) in replay(hist):
            if st_seat != opp:
                continue
            c = self.cnt.get(key)
            if c is None:
                c = np.zeros(3)
                self.cnt[key] = c
            c[KIND_IX[kind]] += 1
        if rec.showdown and rec.holes[opp] is not None and self.snaps:
            a, b = rec.holes[opp]
            lh, ln = math.log(1 - self.beta()), math.log(self.beta())
            for (pre, band_arr, bp) in self.snaps:
                i = hand_class(a, b) if pre else CIDX[a, b]
                lh += math.log(max(float(band_arr[i]), 1e-12))
                ln += math.log(bp)
            d = ln - lh
            self.bn_sum += 1.0 / (1.0 + math.exp(-min(max(d, -50), 50)))
            self.bn_n += 1.0
