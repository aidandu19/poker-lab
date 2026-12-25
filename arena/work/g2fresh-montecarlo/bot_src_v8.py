"""MonteCarlo range bot: infer opponent range from this hand's actions (using
frequencies learned across hands), compute equity by Monte Carlo against that
range, and pick the action with the highest one-step expected value."""
import math
import random
import numpy as np
from pokerlab.engine import Action
from pokerlab.cards import eval_hand, hand_class
from pokerlab.lab.api import preflop_percentile

EQHEX = "@@EQHEX@@"

_E = np.frombuffer(bytes.fromhex(EQHEX), dtype=np.uint8).astype(np.float64).reshape(169, 169) / 255.0

C0 = []
C1 = []
for _a in range(52):
    for _b in range(_a + 1, 52):
        C0.append(_a)
        C1.append(_b)
C0 = np.array(C0, dtype=np.int64)
C1 = np.array(C1, dtype=np.int64)
NC = len(C0)
CLS = np.array([hand_class(int(a), int(b)) for a, b in zip(C0, C1)], dtype=np.int64)
PCT = np.array([preflop_percentile((int(a), int(b))) for a, b in zip(C0, C1)])
# combo -> class one-hot and card masks
_A = np.zeros((NC, 169))
_A[np.arange(NC), CLS] = 1.0
_CARD = np.zeros((NC, 52), dtype=bool)
_CARD[np.arange(NC), C0] = True
_CARD[np.arange(NC), C1] = True
CIDX = {}
for _i in range(NC):
    CIDX[(int(C0[_i]), int(C1[_i]))] = _i

_wb = np.array([0, 13, 26, 40, 51], dtype=np.int64)
eval_hand(1, 2, _wb)
eval_hand(1, 2, _wb[:3])
_wf = np.empty(5, dtype=np.int64)
_wf[:] = _wb
eval_hand(3, 7, _wf)

PRIORS = {
    "sb_first": [3.0, 1.5, 5.5],   # fold, call(limp), raise
    "bb_limp": [0.0, 7.0, 3.0],    # -, check, raise
    "vs_open": [4.0, 4.5, 1.5],
    "vs_iso": [3.0, 5.0, 2.0],
    "vs_3b": [5.0, 3.0, 2.0],
    "vs_4b": [2.5, 4.0, 3.5],
    "p_open": [0.0, 6.0, 4.0],     # postflop not facing: -, check, bet
    "p_face0": [3.5, 5.0, 1.5],    # facing small bet: fold, call, raise
    "p_face1": [4.5, 4.0, 1.5],    # facing big bet
    "p_raise": [4.0, 4.0, 2.0],    # facing a raise postflop
}


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


class _FakeView:
    def __init__(self, seat, board, history, ante):
        self.seat = seat
        self.board = board
        self.history = history
        self.ante = ante


class Bot:
    name = "MC range EV"

    def __init__(self):
        self.cnt = {}
        for k, v in PRIORS.items():
            if k.startswith("p_"):
                for stn in (1, 2, 3):
                    self.cnt[k + str(stn)] = list(v)
            else:
                self.cnt[k] = list(v)
        self.hid = None
        self.events = []
        # consistency stats per phase: sum q, sum fr/2, n  (prior pseudo-obs)
        self.cons = [None, None, None, None]
        for ph, b0 in ((0, 0.06), (1, 0.25), (2, 0.2), (3, 0.2)):
            n0, fr0 = 6.0, 0.4
            self.cons[ph] = [n0 * ((1 - b0) * fr0 / 2 + b0 * 0.5), n0 * fr0 / 2, n0]
        self.dr = {}
        self.bsz = [None] + [[0.7 * 4, 4.0] for _ in range(3)]
        self.ante = 50
        self.rng = random.Random(12345)
        np.random.seed(54321)

    # ---------------------------------------------------------------- stats
    def freqs(self, key):
        c = self.cnt[key]
        s = c[0] + c[1] + c[2]
        return c[0] / s, c[1] / s, c[2] / s

    def node_key(self, street, opp_seat, n_raises, facing, po):
        """Node the opponent faces. n_raises: raises/bets so far this street."""
        if street == 0:
            if n_raises == 0:
                return "sb_first" if opp_seat == 0 else "bb_limp"
            if n_raises == 1:
                return "vs_open" if opp_seat == 1 else "vs_iso"
            return "vs_3b" if n_raises == 2 else "vs_4b"
        if not facing:
            return "p_open" + str(street)
        if n_raises >= 2:
            return "p_raise" + str(street)
        return ("p_face0" if po < 0.27 else "p_face1") + str(street)

    def hand_over(self, record, seat):
        opp = 1 - seat
        oh = record.holes[opp]
        if oh is not None and record.hand_id == self.hid and record.showdown:
            hist = [(e["street"], e["seat"], e["kind"], e["amount"]) for e in record.actions
                    if "seat" in e and e["kind"] != "post"]
            if len(hist) > self.nproc:
                fv = _FakeView(seat, tuple(record.board), hist, self.ante)
                try:
                    self.update_range(fv)
                except Exception:
                    pass
        if oh is not None and self.events and record.hand_id == self.hid:
            ci = CIDX.get((min(oh), max(oh)))
            if ci is not None:
                for q, kind, fr, fc, ph in self.events:
                    qv = float(q[ci])
                    if kind == "agg":
                        c = self.cons[ph]
                        c[0] += qv
                        c[1] += 0.5 * min(max(fr, 0.03), 0.97)
                        c[2] += 1.0
                    elif kind == "call":
                        lo, hi = fr, min(fr + fc, 1.0)
                        inn = 1.0 if lo <= qv < hi else 0.0
                        self.dr_add("ctop", ph, inn, hi - lo, 1.0 if qv < lo else 0.0, lo)
                        cut = hi + 0.1
                        self.dr_add("cbot", ph, inn, hi - lo, 1.0 if qv > cut else 0.0, max(0.0, 1 - cut))
                    else:
                        lo = 0.8 * fr
                        self.dr_add("ktop", ph, 1.0 if qv >= lo else 0.0, 1 - lo, 1.0 if qv < lo else 0.0, lo)
        self.events = []
        street = -1
        sc = [0, 0]
        tot = [0, 0]
        nr = 0
        sb_limped = False
        for e in record.actions:
            k = e.get("kind")
            st = e.get("street", 0)
            if k == "ante":
                tot = [e["amount"], e["amount"]]
                continue
            if k == "post":
                sc[e["seat"]] = e["amount"]
                tot[e["seat"]] += e["amount"]
                street = 0
                continue
            if k == "deal":
                street = st
                sc = [0, 0]
                nr = 0
                continue
            s = e.get("seat")
            if s is None:
                continue
            facing = sc[1 - s] > sc[s]
            tc = sc[1 - s] - sc[s]
            pot = tot[0] + tot[1]
            po = tc / (pot + tc) if tc > 0 else 0.0
            if s == opp:
                key = self.node_key(st, opp, nr, facing, po)
                if key is not None:
                    idx = {"fold": 0, "call": 1, "check": 1, "raise": 2, "bet": 2}.get(k)
                    if idx is not None:
                        self.cnt[key][idx] += 1.0
            if st == 0 and s == 0 and nr == 0 and k == "call":
                sb_limped = True
            if k in ("call",):
                sc[s] += e["amount"]
                tot[s] += e["amount"]
            elif k in ("bet", "raise"):
                pay = e["amount"] - sc[s]
                if s == opp and k == "bet" and st > 0:
                    bs = self.bsz[st]
                    bs[0] += min(1.5, pay / max(1.0, tot[0] + tot[1]))
                    bs[1] += 1.0
                sc[s] = e["amount"]
                tot[s] += pay
                nr += 1

    # ---------------------------------------------------------------- range
    def keys_for(self, board_t):
        """Strength key per combo for a board prefix (cached per hand)."""
        if board_t in self.kcache:
            return self.kcache[board_t]
        if len(board_t) == 0:
            key = -PCT
        else:
            b = np.array(board_t, dtype=np.int64)
            key = np.zeros(NC)
            w = self.w
            for i in np.nonzero(w > 1e-9)[0]:
                key[i] = eval_hand(int(C0[i]), int(C1[i]), b)
        self.kcache[board_t] = key
        return key

    def rankpct(self, key):
        """q per combo: share of range weight that is stronger (0 = nuts)."""
        w = self.w
        order = np.argsort(-key, kind="stable")
        cw = np.cumsum(w[order])
        tot = cw[-1] if cw[-1] > 0 else 1.0
        q = np.empty(NC)
        q[order] = (cw - 0.5 * w[order]) / tot
        return q

    def dr_add(self, name, ph, ni, wi, no, wo):
        k = (name, ph)
        d = self.dr.get(k)
        if d is None:
            d = [0.0, 0.0, 0.0, 0.0]
            self.dr[k] = d
        d[0] += ni
        d[1] += wi
        d[2] += no
        d[3] += wo

    def ratio(self, name, ph, f0):
        d = self.dr.get((name, ph))
        if d is None:
            return f0
        r = ((d[2] + 4.0 * f0) / (d[3] + 2.0)) / ((d[0] + 4.0) / (d[1] + 2.0))
        return min(1.0, max(0.03, r))

    def beta(self, ph):
        sq, sh, n = self.cons[ph]
        b = (sq - sh) / max(0.5 * n - sh, 1e-6)
        return min(0.9, max(0.02, b))

    def floor_for(self, ph, fr):
        b = self.beta(ph)
        fr = min(max(fr, 0.03), 0.97)
        f = b * fr / ((1 - b) * (1 - fr))
        return min(1.0, max(0.02, f))

    def narrow(self, key, kind, fr, fc, street):
        q = self.rankpct(key)
        tau = 0.06
        ph = street
        floor = self.floor_for(ph, fr if kind != "call" else max(fr + fc, 0.05))
        self.events.append((q, kind, fr, fc, ph))
        if kind == "agg":
            m = floor + (1 - floor) * _sig((fr - q) / tau)
        elif kind == "call":
            top = self.ratio("ctop", ph, 0.35 if street > 0 else 0.15)
            floor = self.ratio("cbot", ph, 0.15 if street > 0 else 0.04)
            m = floor + (1 - floor) * _sig((fr + fc - q) / tau)
            m = np.where(q < fr, m * (top + (1 - top) * (q / max(fr, 1e-6))), m)
        else:  # check when a bet was possible
            m = np.where(q < fr * 0.8, self.ratio("ktop", ph, 0.35), 1.0)
        self.w = self.w * m

    def start_hand(self, view):
        self.hid = view.hand_id
        self.w = np.ones(NC)
        dead = list(view.hole)
        self.w[_CARD[:, dead].any(axis=1)] = 0.0
        self.kcache = {}
        self.events = []
        self.nproc = 0
        self.dead_board = 0
        self.st_nr = 0
        self.st_sc = [50, 100]
        self.sb_limped = False

    def update_range(self, view):
        # remove board cards
        if len(view.board) > self.dead_board:
            nb = list(view.board[self.dead_board:])
            self.w[_CARD[:, nb].any(axis=1)] = 0.0
            self.dead_board = len(view.board)
        opp = 1 - view.seat
        hist = view.history
        # replay from scratch for state, process only new entries
        sc = [50, 100]
        tot = [50 + self.ante, 100 + self.ante]
        nr = 0
        cur = 0
        sb_limped = False
        for i, (st, s, k, amt) in enumerate(hist):
            if st != cur:
                cur = st
                sc = [0, 0]
                nr = 0
            facing = sc[1 - s] > sc[s]
            tc = sc[1 - s] - sc[s]
            pot = tot[0] + tot[1]
            po = tc / (pot + tc) if tc > 0 else 0.0
            if i >= self.nproc and s == opp:
                key = self.node_key(st, opp, nr, facing, po)
                if key is not None:
                    ff, fc, fr = self.freqs(key)
                    board_t = tuple(view.board[:[0, 3, 4, 5][st]])
                    kk = self.keys_for(board_t)
                    if k in ("bet", "raise"):
                        self.narrow(kk, "agg", fr, fc, st)
                    elif k == "call":
                        self.narrow(kk, "call", fr, fc, st)
                    elif k == "check" and key.startswith("p_open"):
                        self.narrow(kk, "check", fr, fc, st)
                    elif k == "check" and key == "bb_limp":
                        self.narrow(kk, "check", fr, fc, st)
            if st == 0 and s == 0 and nr == 0 and k == "call":
                sb_limped = True
            if k == "call":
                sc[s] += amt
                tot[s] += amt
            elif k in ("bet", "raise"):
                tot[s] += amt - sc[s]
                sc[s] = amt
                nr += 1
        self.nproc = len(hist)
        self.cur_nr = nr
        self.cur_limped = sb_limped

    # ---------------------------------------------------------------- equity
    def equity_samples(self, view):
        """Returns (q_array_of_samples, win_array) for subrange equities."""
        board = list(view.board)
        w = self.w
        tw = w.sum()
        if tw <= 0:
            self.w = np.ones(NC)
            self.w[_CARD[:, list(view.hole) + board].any(axis=1)] = 0.0
            w = self.w
            tw = w.sum()
        if len(board) == 0:
            # class-level exact preflop equity
            wc = w @ _A
            qkey = -PCT
            q = self.rankpct(qkey)
            return ("pre", q)
        key = self.keys_for(tuple(board))
        q = self.rankpct(key)
        h0, h1 = view.hole
        if len(board) == 5:
            b = np.array(board, dtype=np.int64)
            me = eval_hand(h0, h1, b)
            win = np.where(me > key, 1.0, np.where(me == key, 0.5, 0.0))
            return ("exact", q, win)
        n = 180 if len(board) == 3 else 220
        p = w / tw
        samp = np.random.choice(NC, size=n, p=p)
        used = set(board)
        used.add(h0)
        used.add(h1)
        deck = [c for c in range(52) if c not in used]
        need = 5 - len(board)
        wins = np.empty(n)
        full = np.empty(5, dtype=np.int64)
        full[:len(board)] = board
        nb = len(board)
        rnd = self.rng
        for t in range(n):
            o = samp[t]
            a = int(C0[o])
            bb = int(C1[o])
            got = 0
            while got < need:
                c = deck[int(rnd.random() * len(deck))]
                if c == a or c == bb or (got == 1 and full[nb] == c):
                    continue
                full[nb + got] = c
                got += 1
            m = eval_hand(h0, h1, full)
            op = eval_hand(a, bb, full)
            wins[t] = 1.0 if m > op else (0.5 if m == op else 0.0)
        return ("mc", q[samp], wins)

    def make_eq(self, view):
        res = self.equity_samples(view)
        w = self.w
        if res[0] == "pre":
            q = res[1]
            ci = hand_class(view.hole[0], view.hole[1])
            erow = _E[ci][CLS]
            # card removal handled by w zeroing dead combos

            def eqf(lo, hi):
                m = w * ((q >= lo) & (q < hi))
                s = m.sum()
                if s <= 1e-9:
                    m = w * (np.abs(q - 0.5 * (lo + hi)) < 0.1)
                    s = m.sum()
                    if s <= 1e-9:
                        return float((w * erow).sum() / w.sum())
                return float((m * erow).sum() / s)
            return eqf
        if res[0] == "exact":
            q, win = res[1], res[2]

            def eqf(lo, hi):
                m = w * ((q >= lo) & (q < hi))
                s = m.sum()
                if s <= 1e-9:
                    m = w * (np.abs(q - 0.5 * (lo + hi)) < 0.1)
                    s = m.sum()
                    if s <= 1e-9:
                        return float((w * win).sum() / w.sum())
                return float((m * win).sum() / s)
            return eqf
        qs, wins = res[1], res[2]
        allm = float(wins.mean())

        def eqf(lo, hi):
            sel = (qs >= lo) & (qs < hi)
            n = int(sel.sum())
            mid = 0.5 * (lo + hi)
            prior = allm + (0.5 - mid) * 0.0
            if n == 0:
                sel = np.abs(qs - mid) < 0.15
                n = int(sel.sum())
                if n == 0:
                    return allm
            return float((wins[sel].sum() + 2.0 * prior) / (n + 2.0)) if n < 12 else float(wins[sel].mean())
        return eqf

    # ---------------------------------------------------------------- decide
    def resp_key(self, view, po_opp):
        st = view.street
        if st == 0:
            nr = self.cur_nr + 1
            if nr == 1:
                return "vs_open" if view.seat == 0 else "vs_iso"
            return "vs_3b" if nr == 2 else "vs_4b"
        if self.cur_nr >= 1:
            return "p_raise" + str(st)
        return ("p_face0" if po_opp < 0.27 else "p_face1") + str(st)

    def act(self, view):
        self.ante = view.rules.ante
        if self.hid is None or view.hand_id != self.hid or len(view.history) < self.nproc:
            self.start_hand(view)
        self.update_range(view)
        eqf = self.make_eq(view)
        eq = eqf(0.0, 1.01)
        st = view.street
        me = view.seat
        opp = 1 - me
        P = view.pot
        tc = view.to_call
        ip = (me == 0) if st > 0 else (me == 0)
        if st == 0:
            rz = 0.95 if me == 0 else 0.82
        elif st == 3:
            rz = 1.0
        else:
            rz = 0.97 if ip else 0.88
        # strong hands realise more, weak less
        rz_eff = lambda e: rz * (0.85 + 0.3 * e) if st < 3 else 1.0
        best = None
        opts = []
        if tc > 0:
            opts.append(("f", 0, 0.0))
            e_call = rz_eff(eq) * eq * (P + tc) - tc
            if st == 0 and me == 0 and self.cur_nr == 0:
                # limp: BB may raise behind
                _, _, pr_l = self.freqs("bb_limp")
                eq_rl = eqf(0.0, max(pr_l, 0.03))
                e_chk = rz_eff(eq) * eq * (P + tc) - tc
                e_fr = max(-tc, 0.8 * eq_rl * (P + tc + 500) - tc - 250)
                e_call = (1 - pr_l) * e_chk + pr_l * e_fr
            opts.append(("c", 0, e_call))
        else:
            e_chk = rz_eff(eq) * eq * P
            opp_acted = any(h[0] == st and h[1] == opp for h in view.history)
            if st > 0 and not opp_acted and view.stacks[opp] > 0:
                # opponent acts after my check: may bet; we then call or fold
                _, _, fb = self.freqs("p_open" + str(st))
                fb = min(max(fb, 0.02), 0.98)
                bf = self.bsz[st][0] / self.bsz[st][1]
                b = min(bf * P, view.stacks[me], view.stacks[opp])
                bs_ = self.beta(st)
                eq_b = (1 - bs_) * eqf(0.0, fb) + bs_ * eq
                eq_k = eqf(fb, 1.01)
                rzc = rz if st < 3 else 1.0
                e_face = max(0.0, (rz_eff(eq_b) if st < 3 else 1.0) * eq_b * (P + 2 * b) - b)
                e_back = (rz_eff(eq_k) if st < 3 else 1.0) * eq_k * P
                e_chk = (1 - fb) * e_back + fb * e_face
            opts.append(("c", 0, e_chk))
        if view.can_raise:
            mc = view.committed[me]
            oc = view.committed[opp]
            if st == 0:
                if self.cur_nr == 0 and me == 0:
                    targets = [200, 250, 300, 400]
                else:
                    pot_after = P + tc
                    targets = [oc + 0.4 * pot_after, oc + 0.6 * pot_after, oc + pot_after]
            else:
                pot_after = P + tc
                if tc == 0:
                    targets = [0.33 * P, 0.5 * P, 0.75 * P, P]
                else:
                    targets = [oc + 0.6 * pot_after, oc + pot_after]
            seen = set()
            for tgt in targets:
                R = int(min(max(tgt, view.min_raise_to), view.max_raise_to))
                if R in seen:
                    continue
                seen.add(R)
                a = R - mc
                ocall = R - oc
                pot_before = P + a
                po_opp = ocall / (pot_before + ocall)
                rk = self.resp_key(view, po_opp)
                pf, pc, pr = self.freqs(rk)
                # shift fold by size relative to typical
                if st > 0:
                    adj = (po_opp - 0.26) * 0.8
                    pf = min(0.95, max(0.0, pf + adj))
                    rest = 1 - pf
                    s = pc + pr
                    pc, pr = rest * pc / s, rest * pr / s
                eq_r = eqf(0.0, max(pr, 0.02))
                eq_c = eqf(pr, pr + pc) if pc > 0.01 else eq
                if st == 0:
                    # their raising range: allow some looser
                    eq_r = 0.7 * eq_r + 0.3 * eqf(0.0, max(pr + pc, 0.05))
                else:
                    eq_r = 0.75 * eq_r + 0.25 * eqf(0.0, 1.01)
                newpot = pot_before + ocall
                stack_left = view.stacks[me] - a
                rz2 = rz if st < 3 else 1.0
                if stack_left <= 0:
                    rz2 = 1.0
                e_called = rz_eff(eq_c) * eq_c * newpot - a if rz2 < 1 else eq_c * newpot - a
                # after their re-raise (pot-size), we call or fold
                opp_stack = view.stacks[opp] - ocall
                r2 = min(newpot, opp_stack, stack_left)
                if r2 > 0:
                    fin = newpot + 2 * r2
                    e_rr = max(-a, rz2 * eq_r * fin - a - r2)
                else:
                    e_rr = eq_r * newpot - a
                ev = pf * P + pc * e_called + pr * e_rr
                opts.append(("r", R, ev))
        for o in opts:
            if best is None or o[2] > best[2]:
                best = o
        if best[0] == "r":
            return Action("r", best[1])
        return Action(best[0])
