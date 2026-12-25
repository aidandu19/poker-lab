from pokerlab.engine import Action
from pokerlab.cards import eval_hand, hand_class
from pokerlab.lab.api import preflop_percentile

# ---------------------------------------------------------------- tables
COMBOS = [(a, b) for a in range(52) for b in range(a + 1, 52)]
NC = len(COMBOS)
CA = np.array([c[0] for c in COMBOS], dtype=np.int64)
CB = np.array([c[1] for c in COMBOS], dtype=np.int64)
CAL = [int(c[0]) for c in COMBOS]
CBL = [int(c[1]) for c in COMBOS]
PCT = np.array([preflop_percentile(c) for c in COMBOS])
CARD_MASK = np.zeros((52, NC), dtype=bool)
for _i, (_a, _b) in enumerate(COMBOS):
    CARD_MASK[_a, _i] = True
    CARD_MASK[_b, _i] = True
EQA = np.array(EQT)                     # [169, 20] equity vs top x, x=(k+1)/20


def e_top(cls, x):
    x = min(max(x, 0.05), 1.0)
    k = x * 20 - 1
    k0 = int(k)
    if k0 >= 19:
        return EQA[cls, 19]
    f = k - k0
    return EQA[cls, k0] * (1 - f) + EQA[cls, k0 + 1] * f


def cum(cls, x):
    if x <= 0:
        return 0.0
    return x * e_top(cls, x)


def e_band(cls, lo, hi, eps=0.08, alpha=1.0):
    """Equity vs a hand range that is the percentile band [lo, hi] (soft edges)."""
    lo = max(0.0, lo)
    hi = min(1.0, hi)
    if hi - lo < 0.03:
        mid = (lo + hi) / 2
        lo, hi = max(0.0, mid - 0.015), min(1.0, mid + 0.015)
    inside = (cum(cls, hi) - cum(cls, lo)) / (hi - lo)
    m_in = hi - lo
    m_out = 1.0 - m_in
    if m_out < 1e-6:
        return inside
    out = (cum(cls, 1.0) - cum(cls, hi) + cum(cls, lo)) / m_out
    e = min(eps, eps * m_in / m_out)     # off-band mass is at most eps of the band's mass
    e = e + (1 - alpha) * (1 - e)
    return (m_in * inside + e * m_out * out) / (m_in + e * m_out)


def re_(e, base):
    """Realised equity: weak hands realise less of their raw equity, strong hands more
    (they get paid on later streets). base 1.0 = river (no cards to come)."""
    if base >= 1.0:
        return e
    eta = min(1.15, max(0.6, base + 0.5 * (e - 0.5)))
    return min(e * eta, 0.5 + 0.5 * e)


def size_bucket(frac):
    if frac < 0.6:
        return 0
    if frac < 0.9:
        return 1
    return 2


BUCKET_FRAC = (0.5, 0.75, 1.0)


class Bot:
    name = "g1-equity"

    def __init__(self):
        self.st = {}            # opponent decision counts
        self.hand = None
        self.rng = random.Random(12345)
        self.sz = {}
        self.sd_pre = (0, 0.0, 0.0)
        self.sd_riv = (0, 0.0)
        self.a_pre, self.a_post = 1.0, 1.0

    # ------------------------------------------------------------ opponent stats
    def counts(self, key, prior, weight):
        c = self.st.get(key)
        n = 0.0
        if c is None:
            c = {}
        tot = sum(c.values())
        out = {}
        for k, p in prior.items():
            out[k] = (c.get(k, 0.0) + p * weight) / (tot + weight)
        return out

    def pre_prior(self, seat, nr):
        if nr == 0 and seat == 0:
            return {"f": 0.2, "c": 0.2, "r": 0.6}
        if nr == 0:
            return {"c": 0.7, "r": 0.3}
        if nr == 1:
            return {"f": 0.4, "c": 0.45, "r": 0.15}
        return {"f": 0.4, "c": 0.4, "r": 0.2}

    def pre_stats(self, seat, nr):
        nr = min(nr, 3)
        return self.counts(("p", seat, nr), self.pre_prior(seat, nr), 6.0)

    def face_stats(self, street, bucket, ctx=0, barrel=0, nag=None):
        """Opponent's fold/call/raise shares facing our bet (ctx 0) or our raise of
        their bet (ctx 1), after having called a bet on an earlier street (barrel 1).
        Prior: minimum-defence frequency, so bluffs start at break-even; the fine
        context backs off to the coarse one."""
        s = BUCKET_FRAC[bucket]
        fold = s / (1 + s)
        coarse = self.counts(("fc", street, bucket),
                             {"f": fold, "c": (1 - fold) * 0.85, "r": (1 - fold) * 0.15}, 6.0)
        if ctx == 1:
            coarse = {"f": coarse["f"] * 0.6, "c": 1 - coarse["f"] * 0.6 - coarse["r"],
                      "r": coarse["r"]}
        mid = self.counts(("fc", street, bucket, ctx, barrel), coarse, 6.0)
        if nag is None:
            return mid
        return self.counts(("fc", street, bucket, ctx, barrel, min(nag, 3)), mid, 6.0)

    def open_stats(self, street, seat=None, nag=None):
        coarse = self.counts(("op", street), {"x": 0.6, "b": 0.4}, 6.0)
        if seat is None:
            return coarse
        mid = self.counts(("op", street, seat), coarse, 6.0)
        if nag is None:
            return mid
        return self.counts(("op", street, seat, min(nag, 3)), mid, 6.0)

    def opp_bet_frac(self, street):
        n, tot = self.sz.get(street, (0.0, 0.0))
        return (tot + 0.66 * 4) / (n + 4)

    def alphas(self):
        """How much the opponent's actions say about its cards (1 = fully, 0 = random),
        from showdowns: preflop raisers' percentile and river bettors' hand rank."""
        n, sm, ex = self.sd_pre
        if n > 0:
            a = (0.5 - sm / n) / max(0.05, 0.5 - ex / n)
            a = min(1.0, max(0.0, a))
        else:
            a = 1.0
        a_pre = (n * a + 8.0) / (n + 8.0)
        n2, sm2 = self.sd_riv
        if n2 > 0:
            b = min(1.0, max(0.0, (sm2 / n2 - 0.5) / 0.3))
        else:
            b = 1.0
        a_post = (n2 * b + 8.0) / (n2 + 8.0)
        return a_pre, a_post

    def bump(self, key, out):
        c = self.st.setdefault(key, {})
        c[out] = c.get(out, 0.0) + 1.0

    def hand_over(self, rec, seat):
        opp = 1 - seat
        c = [0, 0]
        street = 0
        nr = 0
        pot = 0
        called_street = -1
        nag = 0
        pre_raise_exp = None
        riv_bet = False
        for e in rec.actions:
            k = e.get("kind")
            if k == "ante":
                pot = e.get("pot", 0)
                continue
            if k == "post":
                c[e["seat"]] = e["amount"]
                pot = e["pot"]
                continue
            if k == "deal":
                street = e["street"]
                c = [0, 0]
                pot = e["pot"]
                continue
            s = e.get("seat")
            if s is None:
                continue
            to_call = c[1 - s] - c[s]
            if s == opp:
                if street == 0:
                    key = ("p", s, min(nr, 3))
                    out = {"fold": "f", "call": "c", "check": "c"}.get(k, "r")
                    self.bump(key, out)
                elif to_call > 0:
                    base = pot - to_call
                    frac = to_call / max(base, 1)
                    out = {"fold": "f", "call": "c"}.get(k, "r")
                    bk = size_bucket(frac)
                    ctx = 1 if c[s] > 0 else 0
                    self.bump(("fc", street, bk), out)
                    brl = 1 if 0 < called_street < street else 0
                    self.bump(("fc", street, bk, ctx, brl), out)
                    self.bump(("fc", street, bk, ctx, brl, min(nag, 3)), out)
                    if k == "call":
                        called_street = street
                else:
                    self.bump(("op", street), "x" if k == "check" else "b")
                    self.bump(("op", street, s), "x" if k == "check" else "b")
                    self.bump(("op", street, s, min(nag, 3)), "x" if k == "check" else "b")
                    if k != "check":
                        n_, t_ = self.sz.get(street, (0.0, 0.0))
                        self.sz[street] = (n_ + 1, t_ + min(1.0, e["amount"] / max(pot, 1)))
                if street == 0 and k == "raise":
                    pre_raise_exp = self.pre_stats(s, nr).get("r", 0.3) / 2
                if street == 3 and k in ("bet", "raise"):
                    riv_bet = True
            if k in ("bet", "raise"):
                c[s] = e["amount"]
                if s == seat:
                    nag += 1
                if street == 0:
                    nr += 1
            elif k == "call":
                c[s] += e["amount"]
            pot = e.get("pot", pot)
        oh = rec.holes[opp]
        if rec.showdown and oh is not None:
            if pre_raise_exp is not None:
                n, sm, ex = self.sd_pre
                self.sd_pre = (n + 1, sm + preflop_percentile(oh), ex + pre_raise_exp)
            if riv_bet and len(rec.board) == 5:
                b = np.array(rec.board, dtype=np.int64)
                me_ = eval_hand(oh[0], oh[1], b)
                sc = self.board_scores(rec.board)
                pct = float((sc < me_).mean() + 0.5 * (sc == me_).mean())
                n2, sm2 = self.sd_riv
                self.sd_riv = (n2 + 1, sm2 + pct)
        self.a_pre, self.a_post = self.alphas()

    @staticmethod
    def board_scores(board):
        b = np.array(board, dtype=np.int64)
        dead = set(board)
        out = []
        for i in range(NC):
            if CAL[i] in dead or CBL[i] in dead:
                continue
            out.append(eval_hand(CAL[i], CBL[i], b))
        return np.array(out)

    # ------------------------------------------------------------ per-hand state
    def new_hand(self, v):
        self.hand = v.hand_id
        self.hpos = 0
        self.band = (0.0, 1.0)        # opponent preflop percentile band
        self.w = None
        self.strength = {}            # street -> (scores, pct) arrays for all combos
        self.cache = {}

    def board_strength(self, board, street):
        got = self.strength.get(street)
        if got is not None:
            return got
        b = np.array(board, dtype=np.int64)
        dead = set(board)
        sc = np.zeros(NC, dtype=np.int64)
        valid = np.ones(NC, dtype=bool)
        for i in range(NC):
            a = CAL[i]
            bb = CBL[i]
            if a in dead or bb in dead:
                valid[i] = False
                continue
            sc[i] = eval_hand(a, bb, b)
        vs = np.sort(sc[valid])
        n = len(vs)
        pct = (np.searchsorted(vs, sc, "left") + np.searchsorted(vs, sc, "right")) / (2.0 * n)
        if street < 3:
            pct = np.maximum(pct, self.draw_strength(board, street))
        pct[~valid] = 0.0
        got = (sc, pct, valid)
        self.strength[street] = got
        return got

    @staticmethod
    def draw_strength(board, street):
        """Strength floor for drawing hands, roughly their equity rank vs a random hand."""
        bsc = np.zeros(4, dtype=np.int64)
        bmask = 0
        for c in board:
            bsc[c & 3] += 1
            bmask |= 1 << (c >> 2)
        sa = CA & 3
        sb = CB & 3
        ca = bsc[sa] + 1 + (sb == sa)
        cb = bsc[sb] + 1 + (sb == sa)
        fd = (ca == 4) | (cb == 4)
        m = bmask | (1 << (CA >> 2)) | (1 << (CB >> 2))

        def straight(x):
            x = (x << 1) | ((x >> 12) & 1)        # ace also low
            return (x & (x >> 1) & (x >> 2) & (x >> 3) & (x >> 4)) != 0

        made = straight(m)
        bstraight = straight(np.int64(bmask))
        outs = np.zeros(NC, dtype=np.int64)
        for r in range(13):
            bit = 1 << r
            if bmask & bit:
                add = (m & bit) == 0
            else:
                add = (m & bit) == 0
            outs += add & straight(m | bit) & ~straight(np.int64(bmask | bit))
        win4 = outs
        oesd = (win4 >= 2) & ~made
        gut = (win4 == 1) & ~made
        if street == 1:
            d = np.where(fd & oesd, 0.8, np.where(fd, 0.62, np.where(oesd, 0.55,
                         np.where(gut, 0.4, 0.0))))
        else:
            d = np.where(fd & oesd, 0.6, np.where(fd, 0.45, np.where(oesd, 0.4,
                         np.where(gut, 0.25, 0.0))))
        return d

    def init_range(self, v):
        lo, hi = self.band
        inb = (PCT >= lo - 1e-9) & (PCT <= hi + 1e-9)
        m_in = max(hi - lo, 0.01)
        e = min(0.08, 0.08 * m_in / max(1e-6, 1 - m_in))
        e = e + (1 - self.a_pre) * (1 - e)
        w = np.where(inb, 1.0, e)
        for c in v.hole:
            w[CARD_MASK[c]] = 0.0
        self.w = w

    def sync(self, v):
        if self.hand != v.hand_id or len(v.history) < self.hpos:
            self.new_hand(v)
        opp = 1 - v.seat
        hist = v.history
        # replay commitments to know context of each opponent action
        c = [50, 100]
        street = 0
        nr = 0
        pot = 250
        called_street = -1
        nag = 0
        for i, (st, s, k, amt) in enumerate(hist):
            if st != street:
                street = st
                c = [0, 0]
            to_call = c[1 - s] - c[s]
            ctx = (size_bucket(to_call / max(pot - to_call, 1)), 1 if c[s] > 0 else 0,
                   1 if 0 < called_street < st else 0, nag)
            if i >= self.hpos and s == opp:
                if st == 0:
                    ps = self.pre_stats(s, nr)
                    fr = ps.get("r", 0.0)
                    fc = ps.get("c", 0.0)
                    lo, hi = self.band
                    span = hi - lo
                    if k in ("raise", "bet"):
                        self.band = (lo, lo + span * max(fr, 0.03))
                    elif k == "call" or k == "check":
                        self.band = (lo + span * fr, lo + span * min(1.0, fr + fc))
                else:
                    if self.w is None:
                        self.init_range(v)
                    self.update_post(v, st, k, to_call, ctx)
            if s == opp and k == "call" and st > 0:
                called_street = st
            if k in ("bet", "raise"):
                if s != opp:
                    nag += 1
                pot += amt - c[s]
                c[s] = amt
                if st == 0:
                    nr += 1
            elif k == "call":
                pot += amt
                c[s] += amt
        self.hpos = len(hist)
        self.called_street = called_street
        self.nag = nag

    def update_post(self, v, st, k, to_call, ctx):
        board = v.board[:[0, 3, 4, 5][st]]
        sc, pct, valid = self.board_strength(board, st)
        w = self.w
        w[~valid] = 0.0
        if to_call == 0:
            f = self.open_stats(st, 1 - v.seat, ctx[3])["b"]
            V = 0.35
            if k in ("bet", "raise"):
                vf = min(f, V)
                b = max(0.0, f - V) / (1 - V)
                mult = np.where(pct > 1 - vf, 1.0, max(b, 0.04))
            else:
                vf = min(f, V)
                mult = np.where(pct > 1 - vf, 0.3, 1.0)
            w *= self.a_post * mult + (1 - self.a_post)
        else:
            fs = self.face_stats(st, *ctx)
            if k in ("raise", "bet"):
                f = fs["r"]
                V = 0.15
                vf = min(f, V)
                b = max(0.0, f - V) / (1 - V)
                w *= self.a_post * np.where(pct > 1 - vf, 1.0, max(b, 0.03)) + (1 - self.a_post)
            elif k == "call":
                q = fs["c"] / max(1e-6, fs["c"] + fs["f"])
                thr = self.wquant(pct, w, 1 - q)
                w *= self.a_post * np.where(pct >= thr, 1.0, 0.2) + (1 - self.a_post)
        s_ = w.sum()
        if s_ <= 0:
            self.w = valid.astype(float)

    @staticmethod
    def wquant(vals, w, q):
        tot = w.sum()
        if tot <= 0:
            return 0.0
        order = np.argsort(vals)
        cw = np.cumsum(w[order]) / tot
        j = int(np.searchsorted(cw, q))
        j = min(j, len(order) - 1)
        return vals[order[j]]

    # ------------------------------------------------------------ equity vs range
    def range_eq(self, v):
        """Returns (opp_strength_samples, outcome_samples) drawn from the opponent range."""
        key = (v.street, len(v.history))
        got = self.cache.get(key)
        if got is not None:
            return got
        board = list(v.board)
        st = v.street
        sc, pct, valid = self.board_strength(board, st)
        w = self.w.copy()
        for c in board:
            w[CARD_MASK[c]] = 0.0
        w[~valid] = 0.0
        tot = w.sum()
        if tot <= 0:
            w = valid.astype(float)
            for c in v.hole:
                w[CARD_MASK[c]] = 0.0
            tot = w.sum()
        h0, h1 = v.hole
        if st == 3:
            me = eval_hand(h0, h1, np.array(board, dtype=np.int64))
            out = np.where(sc < me, 1.0, np.where(sc == me, 0.5, 0.0))
            m = w > 0
            got = (pct[m], out[m], w[m] / tot)
        else:
            n = 220
            idx = np.random.choice(NC, n, p=w / tot)
            used = set(board)
            used.add(h0)
            used.add(h1)
            deck = [x for x in range(52) if x not in used]
            nd = len(deck)
            nb = len(board)
            need = 5 - nb
            full = np.empty(5, dtype=np.int64)
            for i in range(nb):
                full[i] = board[i]
            outs = np.empty(n)
            rr = self.rng.randrange
            for j in range(n):
                ci = int(idx[j])
                a = CAL[ci]
                b = CBL[ci]
                picked = []
                while len(picked) < need:
                    x = deck[rr(nd)]
                    if x != a and x != b and x not in picked:
                        picked.append(x)
                for t in range(need):
                    full[nb + t] = picked[t]
                m_ = eval_hand(h0, h1, full)
                o_ = eval_hand(a, b, full)
                outs[j] = 1.0 if m_ > o_ else (0.5 if m_ == o_ else 0.0)
            got = (pct[idx], outs, np.full(n, 1.0 / n))
        self.cache[key] = got
        return got

    @staticmethod
    def eq_top(sample, q):
        """Equity vs the strongest share q of the opponent range."""
        ps, outs, ws = sample
        if q >= 0.999:
            return float((outs * ws).sum() / ws.sum())
        order = np.argsort(-ps)
        cw = np.cumsum(ws[order])
        cw = cw / cw[-1]
        k = int(np.searchsorted(cw, max(q, 0.05))) + 1
        k = max(k, min(len(order), 12))
        sel = order[:k]
        return float((outs[sel] * ws[sel]).sum() / ws[sel].sum())

    # ------------------------------------------------------------ decisions
    def act(self, v):
        self.sync(v)
        if v.street == 0:
            return self.preflop(v)
        if self.w is None:
            self.init_range(v)
        return self.postflop(v)

    def preflop(self, v):
        me = v.seat
        opp = 1 - me
        cls = hand_class(v.hole[0], v.hole[1])
        lo, hi = self.band
        nr = sum(1 for h in v.history if h[2] in ("raise", "bet"))
        T_me = v.committed[me]
        P = v.pot
        eta = 0.97 if me == 0 else 0.86
        E = e_band(cls, lo, hi, alpha=self.a_pre)
        stack_tot = T_me + v.stacks[me]
        options = []
        C = v.to_call
        if C > 0:
            options.append((0.0, Action("f")))
            X = v.committed[opp]
            options.append((re_(E, eta) * (100 + 2 * X) - (X - T_me), Action("c")))
        else:
            options.append((re_(E, eta) * P, Action("c")))
        if v.can_raise:
            ns = self.pre_stats(opp, nr + 1)
            F = ns.get("f", 0.0)
            R = ns.get("r", 0.0)
            Cc = 1.0 - F - R
            span = hi - lo
            E_c = e_band(cls, lo, lo + span * (1 - F), alpha=self.a_pre)
            E_r = e_band(cls, lo, lo + span * max(R, 0.03), alpha=self.a_pre)
            if F == 0.0 and C == 0:   # BB facing our raise after limp: no fold option for them? keep
                pass
            cands = sorted(set([v.min_raise_to, (v.min_raise_to + v.max_raise_to) // 2,
                                v.max_raise_to]))
            for A in cands:
                call_ev = re_(E_c, eta) * (100 + 2 * A) - (A - T_me)
                X2 = min(3 * A + 100, stack_tot)
                rr_ev = max(-(A - T_me), re_(E_r, eta) * (100 + 2 * X2) - (X2 - T_me))
                ev = F * P + Cc * call_ev + R * rr_ev
                options.append((ev, Action("r", int(A))))
        options.sort(key=lambda t: -t[0])
        self.dbg = options
        return options[0][1]

    def check_ev(self, v, sample, eta):
        """EV of checking out of position: the opponent bets its modelled betting range
        (value + bluffs at the observed frequency), we then fold, call or raise pot."""
        me = v.seat
        opp = 1 - me
        P = v.pot
        ps, outs, ws = sample
        f = self.open_stats(v.street, opp, self.nag)["b"]
        V = 0.35
        vf = min(f, V)
        b = max(0.0, f - V) / (1 - V)
        wb = np.where(ps > 1 - vf, 1.0, max(b, 0.04))
        a = self.a_post
        wb = a * wb + (1 - a) * f
        wsum = ws.sum()
        pb = float((wb * ws).sum() / wsum)
        wx = (1 - wb) * ws
        E_x = float((wx * outs).sum() / max(wx.sum(), 1e-9))
        wbb = wb * ws
        E_b = float((wbb * outs).sum() / max(wbb.sum(), 1e-9))
        B = self.opp_bet_frac(v.street) * P
        B = min(B, v.stacks[opp])
        ev_call = re_(E_b, eta) * (P + 2 * B) - B
        best = max(0.0, ev_call)
        A = min(B + P + 2 * B, v.stacks[me], v.stacks[opp])
        if A > B * 1.5:
            barrel = 1 if 0 < self.called_street < v.street else 0
            F = self.face_stats(v.street, 2, 1, barrel, self.nag + 1)["f"]
            E_br = self.eq_top((ps, outs, wbb), 1 - F)
            ev_raise = F * (P + B) + (1 - F) * (re_(E_br, eta) * (P + B + A + (A - B)) - A)
            best = max(best, ev_raise)
        return (1 - pb) * re_(E_x, eta) * P + pb * best

    def postflop(self, v):
        me = v.seat
        opp = 1 - me
        sample = self.range_eq(v)
        E = self.eq_top(sample, 1.0)
        P = v.pot
        C = v.to_call
        river = v.street == 3
        ip = me == 0
        eta = 1.0 if river else (0.97 if ip else 0.9)
        my_c = v.committed[me]
        opp_c = v.committed[opp]
        options = []
        if C > 0:
            options.append((0.0, Action("f")))
            options.append((re_(E, eta) * (P + C) - C, Action("c")))
        elif ip:
            options.append((re_(E, 1.0 if river else eta) * P, Action("c")))
        else:
            options.append((self.check_ev(v, sample, eta), Action("c")))
        if v.can_raise:
            cands = set()
            for frac in BUCKET_FRAC:
                A = opp_c + frac * (P + C)
                cands.add(int(min(max(A, v.min_raise_to), v.max_raise_to)))
            for A in sorted(cands):
                bet = A - opp_c
                frac = bet / max(P + C, 1)
                fs = self.face_stats(v.street, size_bucket(frac), 1 if opp_c > 0 else 0,
                                     1 if 0 < self.called_street < v.street else 0, self.nag + 1)
                F = fs["f"]
                E_c = self.eq_top(sample, 1 - F)
                pot_called = P + (A - my_c) + (A - opp_c)
                ev = F * P + (1 - F) * (re_(E_c, eta) * pot_called - (A - my_c))
                options.append((ev, Action("r", int(A))))
        options.sort(key=lambda t: -t[0])
        self.dbg = options
        return options[0][1]
