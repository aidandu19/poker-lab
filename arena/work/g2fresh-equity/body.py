
RANKV = [0.0] * 52


def _cls(a, b):
    r0, r1 = a >> 2, b >> 2
    hi, lo = max(r0, r1), min(r0, r1)
    row, col = 12 - hi, 12 - lo
    if r0 == r1 or (a & 3) == (b & 3):
        return row * 13 + col
    return col * 13 + row


def _ncombo(idx):
    row, col = divmod(idx, 13)
    return 6 if row == col else (4 if row < col else 12)


MID = [PCT[i] - _ncombo(i) / 2652.0 for i in range(169)]
QG = [0.0] + QS
CUM = [[0.0] + [EQT[i][k] * QS[k] for k in range(len(QS))] for i in range(169)]

COMBOS = []
for _a in range(52):
    for _b in range(_a + 1, 52):
        COMBOS.append((_a, _b, MID[_cls(_a, _b)]))

PRIORS = {
    "sb_first": {"r": 0.6, "c": 0.1, "f": 0.3},
    "bb_vs_limp": {"r": 0.3, "c": 0.7},
    "r1_bb": {"r": 0.12, "c": 0.5, "f": 0.38},
    "r1_sb": {"r": 0.1, "c": 0.5, "f": 0.4},
    "r2": {"r": 0.1, "c": 0.4, "f": 0.5},
    "free": {"r": 0.4, "c": 0.6},
    "facing": {"r": 0.1, "c": 0.45, "f": 0.45},
}
PW = 6.0


def _cumeq(cls, q):
    if q <= 0:
        return 0.0
    if q >= 1:
        return CUM[cls][-1]
    k = bisect.bisect_right(QG, q) - 1
    t = (q - QG[k]) / (QG[k + 1] - QG[k])
    c = CUM[cls]
    return c[k] + t * (c[k + 1] - c[k])


def eq_band(cls, lo, hi):
    if hi - lo < 0.03:
        m = (lo + hi) / 2
        lo, hi = max(0.0, m - 0.015), min(1.0, m + 0.015)
    return (_cumeq(cls, hi) - _cumeq(cls, lo)) / (hi - lo)


def _kind(k):
    if k in ("raise", "bet"):
        return "r"
    if k in ("call", "check"):
        return "c"
    return "f"


def walk(acts):
    """Yield (street, seat, situation key, kind, facing) for each betting action."""
    nr = 0
    cur = -1
    first = True
    facing = False
    for (st, seat, kind, amt) in acts:
        if st != cur:
            cur = st
            facing = False
        k = _kind(kind)
        if st == 0:
            if nr == 0:
                key = "sb_first" if seat == 0 else "bb_vs_limp"
            elif nr == 1:
                key = "r1_bb" if seat == 1 else "r1_sb"
            else:
                key = "r2"
            yield st, seat, key, k, facing
            if k == "r":
                nr += 1
        else:
            key = "facing" if facing else "free"
            yield st, seat, key, k, facing
            if k == "r":
                facing = True
            elif k == "c":
                facing = False


class Bot:
    name = "RangeEquity"

    def __init__(self):
        self.cnt = {k: dict(v) for k, v in PRIORS.items()}
        for k in self.cnt:
            for a in self.cnt[k]:
                self.cnt[k][a] *= PW
        self.hand = -1
        self.sd = {"sa": [0, 0.0], "sc": [0, 0.0], "sk": [0, 0.0]}
        self.mine = {1: [0, 0], 2: [0, 0], 3: [0, 0]}
        self.cache = {}
        self.rng = random.Random(7)
        evaluate(np.array([0, 5, 10, 15, 20, 30, 40], dtype=np.int64))
        equity_vs_random(0, 5, np.array([10, 15, 20], dtype=np.int64), 4)

    # ---------------------------------------------------------------- stats
    def freq(self, key, st=0):
        d = self.cnt[key]
        s = sum(d.values())
        f = {a: d[a] / s for a in d}
        if st:
            e = self.cnt.get(key + str(st))
            if e:
                n = sum(e.values()) + 8.0
                f = {a: (e.get(a, 0.0) + 8.0 * f[a]) / n for a in f}
        return f

    def hand_over(self, record, seat):
        acts = [(a["street"], a["seat"], a["kind"], a.get("amount", 0)) for a in record.actions
                if "seat" in a and a["kind"] not in ("post", "ante")]
        oh = record.holes[1 - seat] if record.holes else None
        for st, s, key, k, facing in walk(acts):
            if s == seat and key == "facing":
                self.mine[st][0] += 1
                if k == "f":
                    self.mine[st][1] += 1
        board = list(record.board)
        for st, s, key, k, facing in walk(acts):
            if s != seat and oh is not None and st > 0 and k in ("r", "c") and \
                    len(board) >= [0, 3, 4, 5][st]:
                x = equity_vs_random(oh[0], oh[1], np.array(board[:[0, 3, 4, 5][st]],
                                                             dtype=np.int64), 60)
                d = self.sd["sa" if k == "r" else ("sc" if key == "facing" else "sk")]
                d[0] += 1
                d[1] += x
            if s != seat:
                d = self.cnt[key]
                if k in d:
                    d[k] += 1.0
                    if st > 0:
                        e = self.cnt.setdefault(key + str(st), {})
                        e[k] = e.get(k, 0.0) + 1.0

    # ---------------------------------------------------------------- ranges
    def pre_band(self, history, me):
        lo, hi = 0.0, 1.0
        for st, s, key, k, facing in walk([h for h in history if h[0] == 0]):
            if s == me:
                continue
            f = self.freq(key)
            pr = f.get("r", 0.0)
            pc = f.get("c", 0.0)
            w = hi - lo
            if k == "r":
                hi = lo + w * pr
            elif k == "c":
                if key == "bb_vs_limp":
                    lo = lo + w * pr
                else:
                    lo, hi = lo + w * pr, lo + w * (pr + pc)
        if hi - lo < 0.02:
            hi = min(1.0, lo + 0.02)
        return lo, hi

    def thresholds(self, po, st=0):
        fr = self.freq("free", st)
        b = min(0.95, max(0.03, fr["r"]))
        beta = min(0.15, b * 0.5)
        tb = (1 - b) / (1 - beta)
        fc = self.freq("facing", st)
        tr = 1 - max(0.02, fc["r"]) * 0.9
        tc = min(0.98, max(0.0, 1 - (fc["r"] + fc["c"]) + (po - 0.3)))
        la, lc = self.lam()
        cf = min(0.98, max(0.02, fc["r"] + fc["c"]))
        return tb, beta, tr, tc, la, lc, b, max(0.02, fc["r"]), cf

    def lam(self):
        """How much the opponent's bets and calls track hand strength, from showdowns.
        Gap between the shown strength of bet (or call) hands and of check hands, scaled so
        a pure threshold player is about 1 and a random actor is 0; shrunk to a prior."""
        nk, xk = self.sd["sk"]
        out = []
        for key, scale, prior in (("sa", 0.22, 0.2), ("sc", 0.14, 0.12)):
            n, sx = self.sd[key]
            m = min(n, nk)
            gap = (sx / n - xk / nk) if m > 0 else prior
            gap = (m * gap + 10 * prior) / (m + 10)
            out.append(min(1.0, max(0.0, gap / scale)))
        return out

    def strength(self, cards, board, hole):
        """Equity of each combo against a random hand: what threshold bots act on."""
        used = set(board) | set(hole)
        bd = np.array(board, dtype=np.int64)
        out = []
        if len(board) == 5:
            deck = [c for c in range(52) if c not in used]
            bl = list(board)
            ref = sorted(evaluate(np.array(bl + self.rng.sample(deck, 2), dtype=np.int64))
                         for _ in range(80))
            for (a, b) in cards:
                if a in used or b in used:
                    out.append(0.0)
                    continue
                sc = evaluate(np.array(bl + [a, b], dtype=np.int64))
                out.append((bisect.bisect_left(ref, sc) + bisect.bisect_right(ref, sc)) / 160.0)
            return out
        for (a, b) in cards:
            if a in used or b in used:
                out.append(0.0)
            else:
                out.append(equity_vs_random(a, b, bd, 20))
        return out

    def post_model(self, v):
        me = v.seat
        if self.hand != v.hand_id:
            self.hand = v.hand_id
            self.cache = {}
        if "combos" not in self.cache:
            lo, hi = self.pre_band(v.history, me)
            h = set(v.hole)
            pool = [(a, b) for (a, b, p) in COMBOS if lo <= p <= hi and a not in h and b not in h]
            if len(pool) < 40:
                pool = [(a, b) for (a, b, p) in COMBOS if a not in h and b not in h]
            self.cache["combos"] = [self.rng.choice(pool) for _ in range(80)]
        combos = self.cache["combos"]
        nbs = [0, 3, 4, 5]
        xs = {}
        for st in range(1, v.street + 1):
            key = ("x", st)
            if key not in self.cache:
                self.cache[key] = self.strength(combos, v.board[:nbs[st]], v.hole)
            xs[st] = self.cache[key]
        w = [1.0] * len(combos)
        bset = set(v.board)
        for i, (a, b) in enumerate(combos):
            if a in bset or b in bset:
                w[i] = 0.0
        ths = {st: self.thresholds(0.3, st) for st in range(1, v.street + 1)}
        for st, s, key, k, facing in walk([h for h in v.history if h[0] > 0]):
            if s == me:
                continue
            tb, beta, tr, tc, la, lc, fb, fr_, fcn = ths[st]
            x = xs[st]
            for i in range(len(w)):
                if w[i] == 0.0:
                    continue
                xi = x[i]
                if key == "free":
                    pb = la * (1.0 if xi >= tb else beta) + (1 - la) * fb
                    w[i] *= pb if k == "r" else (1 - pb) * 0.75 + 0.25
                else:
                    praise = la * (1.0 if xi >= tr else 0.03) + (1 - la) * fr_
                    pcont = lc * (1.0 if xi >= tc else 0.1) + (1 - lc) * fcn
                    if k == "r":
                        w[i] *= praise
                    elif k == "c":
                        w[i] *= max(0.03, pcont - praise * 0.7)
        rkey = ("res", v.street)
        if rkey not in self.cache:
            self.cache[rkey] = self.showdowns(v, combos)
        res = self.cache[rkey]
        return combos, w, res, xs[v.street]

    def showdowns(self, v, combos):
        bl = list(v.board)
        need = 5 - len(bl)
        used = set(bl) | set(v.hole)
        h0, h1 = v.hole
        res = []
        if need == 0:
            m = evaluate(np.array(bl + [h0, h1], dtype=np.int64))
            for (a, b) in combos:
                if a in used or b in used:
                    res.append(0.5)
                    continue
                o = evaluate(np.array(bl + [a, b], dtype=np.int64))
                res.append(1.0 if m > o else (0.5 if m == o else 0.0))
            return res
        deck = [c for c in range(52) if c not in used]
        runs = []
        for _ in range(20):
            run = self.rng.sample(deck, need)
            full = bl + run
            runs.append((set(run), full, evaluate(np.array(full + [h0, h1], dtype=np.int64))))
        nr = len(runs)
        for i, (a, b) in enumerate(combos):
            if a in used or b in used:
                res.append(0.5)
                continue
            tot = 0.0
            got = 0
            j = i
            tries = 0
            while got < 3 and tries < nr:
                rs, full, m = runs[j % nr]
                j += 7
                tries += 1
                if a in rs or b in rs:
                    continue
                o = evaluate(np.array(full + [a, b], dtype=np.int64))
                tot += 1.0 if m > o else (0.5 if m == o else 0.0)
                got += 1
            res.append(tot / got if got else 0.5)
        return res

    # ---------------------------------------------------------------- acting
    def act(self, v):
        try:
            if v.street == 0:
                return self.preflop(v)
            return self.postflop(v)
        except Exception:
            if v.to_call == 0:
                return Action("c")
            return Action("c") if v.pot_odds() < 0.25 else Action("f")

    def mdf_bonus(self, v):
        """Minimum defence frequency guard: if we fold more often than 1 - MDF for this bet
        size against an opponent whose bets carry little information, lower the equity bar."""
        n, f = self.mine[v.street]
        if n < 25:
            return 0.0
        po = v.pot_odds()
        mdf = 1.0 - po / (1.0 - po) if po < 0.5 else 0.0
        over = f / n - (1.0 - mdf) - 0.05
        if over <= 0:
            return 0.0
        la = self.lam()[0]
        return min(0.08, over * 0.5 * (1.0 - la))

    def real(self, eq, ip):
        """Equity realisation: weak hands get pushed off their equity, more so out of position."""
        return min(1.0, (0.85 + 0.25 * eq) if ip else (0.68 + 0.34 * eq))

    def allin_ev(self, eq, v):
        me = v.seat
        return eq * 6000 - v.stacks[me]

    def preflop(self, v):
        me = v.seat
        cls = _cls(v.hole[0], v.hole[1])
        lo, hi = self.pre_band(v.history, me)
        nr = sum(1 for h in v.history if h[0] == 0 and h[2] == "raise")
        pot = v.pot
        opp_c = v.committed[1 - me]
        my_c = v.committed[me]
        best = ("f", 0, 0.0)
        if v.to_call == 0:
            best = ("c", 0, 0.0)
        if nr == 0 and me == 0:
            # SB first in: limp or open
            fb = self.freq("bb_vs_limp")
            echeck = eq_band(cls, fb["r"], 1.0)
            eraise = eq_band(cls, 0.0, max(0.03, fb["r"]))
            iso = 350
            ev_limp = (1 - fb["r"]) * (echeck * 400 * 0.95 - 50) + fb["r"] * max(
                -50.0, eraise * 0.9 * (100 + 2 * iso) - (iso - 50))
            if ev_limp > best[2]:
                best = ("c", 0, ev_limp)
            f = self.freq("r1_bb")
            for size in (250, 350, v.max_raise_to):
                if not v.can_raise or size > v.max_raise_to:
                    continue
                inv = size - my_c
                ec = eq_band(cls, f["r"], f["r"] + f["c"])
                er = eq_band(cls, 0.0, max(0.03, f["r"]))
                ev = f["f"] * pot + f["c"] * (ec * 0.97 * (pot + inv + size - opp_c) - inv) + \
                    f["r"] * max(-inv, er * 6000 - v.stacks[me])
                if ev > best[2]:
                    best = ("r", size, ev)
        elif v.to_call == 0:
            # BB after a limp: check or iso
            ec0 = eq_band(cls, lo, hi)
            best = ("c", 0, ec0 * pot * 0.85)
            f = self.freq("r1_sb")
            w = hi - lo
            for size in (350, v.max_raise_to):
                if not v.can_raise:
                    continue
                inv = size - my_c
                ec = eq_band(cls, lo + w * f["r"], lo + w * (f["r"] + f["c"]))
                er = eq_band(cls, lo, lo + w * max(0.03, f["r"]))
                ev = f["f"] * pot + f["c"] * (ec * 0.85 * (pot + 2 * inv) - inv) + \
                    f["r"] * max(-inv, er * 6000 - v.stacks[me])
                if ev > best[2]:
                    best = ("r", size, ev)
        else:
            eq = eq_band(cls, lo, hi)
            real = self.real(eq, me == 0)
            committed_call = (v.to_call + my_c) > 600 or nr >= 2
            if committed_call:
                ev_call = self.allin_ev(eq, v) if v.to_call < v.stacks[me] else eq * 6000 - v.stacks[me]
                ev_call = max(ev_call, eq * (pot + v.to_call) * real - v.to_call)
            else:
                ev_call = eq * (pot + v.to_call) * real - v.to_call
            if ev_call > best[2]:
                best = ("c", 0, ev_call)
            if v.can_raise:
                f = self.freq("r2")
                w = hi - lo
                fold = f["f"]
                econt = eq_band(cls, lo, lo + w * max(0.03, f["r"] + f["c"]))
                ev_r = fold * pot + (1 - fold) * (econt * 6000 - v.stacks[me])
                if ev_r > best[2]:
                    best = ("r", v.max_raise_to, ev_r)
        if best[0] == "r":
            return Action("r", int(best[1]))
        if best[0] == "f" and v.to_call == 0:
            return Action("c")
        return Action(best[0])

    def postflop(self, v):
        me = v.seat
        combos, w, res, x = self.post_model(v)
        sw = sum(w)
        if sw <= 1e-9:
            w = [1.0 if (a not in v.board and b not in v.board) else 0.0 for (a, b) in combos]
            sw = sum(w) or 1.0
        eq = sum(wi * ri for wi, ri in zip(w, res)) / sw
        pot = v.pot
        river = v.street == 3
        ip = me == 0
        behind = v.stacks[me]
        opp_c = v.committed[1 - me]
        my_c = v.committed[me]
        allin = v.rules.stack_bb * 200

        def bet_ev(target):
            add = target - my_c
            their = target - opp_c
            po = their / (pot + add + their)
            tb, beta, tr, tc, la, lc, fb, fr_, fcn = self.thresholds(po, v.street)
            fw = cw = cr = rw = rr = 0.0
            for wi, ri, xi in zip(w, res, x):
                if wi == 0.0:
                    continue
                pc = lc * (1.0 if xi >= tc else 0.06) + (1 - lc) * fcn
                pr = la * (1.0 if xi >= tr else 0.02) + (1 - la) * fr_
                pr = min(pr, pc)
                fw += wi * (1 - pc)
                cw += wi * (pc - pr)
                cr += wi * (pc - pr) * ri
                rw += wi * pr
                rr += wi * pr * ri
            F = fw / sw
            C = cw / sw
            R = rw / sw
            ec = cr / cw if cw > 0 else eq
            er = rr / rw if rw > 0 else eq
            final = pot + add + their
            rb = 1.0 if river else self.real(ec, ip) + 0.04
            ev = F * pot + C * (ec * rb * final - add)
            if R > 0:
                ev += R * max(-add, er * allin - behind)
            return ev

        opts = []
        if v.to_call == 0:
            rk = (1.0 if ip else 0.93) if river else self.real(eq, ip)
            opts.append(("c", 0, eq * pot * rk))
            if v.can_raise:
                seen = set()
                for frac in (0.33, 0.5, 0.75, 1.0):
                    t = int(min(max(frac * pot, v.min_raise_to), v.max_raise_to))
                    if behind - t < 0.25 * (pot + 2 * t):
                        t = v.max_raise_to
                    if t in seen:
                        continue
                    seen.add(t)
                    opts.append(("r", t, bet_ev(t)))
        else:
            rc = 1.0 if river else self.real(eq, ip)
            opts.append(("f", 0, 0.0))
            opts.append(("c", 0, eq * (pot + v.to_call) * rc - v.to_call
                         + self.mdf_bonus(v) * (pot + v.to_call)))
            if v.can_raise:
                t = v.max_raise_to
                opts.append(("r", t, bet_ev(t)))
                t2 = int(max(v.min_raise_to, opp_c + 0.6 * (pot + v.to_call)))
                if t2 < t and behind - (t2 - my_c) > 0.4 * (pot + 2 * t2):
                    opts.append(("r", t2, bet_ev(t2)))
        margin = 0.02 * pot
        best = max(opts, key=lambda o: o[2] - (margin if o[0] == "r" else 0.0))
        if best[0] == "r":
            return Action("r", int(best[1]))
        return Action(best[0])
