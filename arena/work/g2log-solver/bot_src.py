"""g2log-solver: best-response tables solved offline against each field archetype.

Offline (solve_all.py, pf.py in this folder): for each archetype in the field,
an exact best response on sampled deals in a bucket abstraction (our equity-vs-random
bucket, the opponent's known parametric policy). Preflop BR over 169 classes uses the
postflop BR values. Online: a Bayesian classifier picks which solved table to play.
"""
import math
import numpy as np
from pokerlab.engine import Action
from pokerlab.cards import equity_vs_random, river_strength, hand_class
from pokerlab.lab.api import preflop_percentile

#@@TABLES@@

STY = {  # open, limp, iso, defend, tb, open_size, bet_frac
    "nit": (0.32, 0.0, 0.12, 0.35, 0.05, 300, 0.6),
    "tag": (0.62, 0.0, 0.30, 0.62, 0.12, 250, 0.66),
    "lag": (0.85, 0.0, 0.45, 0.78, 0.20, 250, 0.75),
    "station": (0.20, 0.60, 0.05, 0.85, 0.03, 200, 0.5),
    "maniac": (0.97, 0.0, 0.75, 0.90, 0.40, 350, 1.2),
}
UNKNOWN_TABLE = "solverfit"
MODELS = ["nit", "tag", "lag", "station", "maniac", "potodds", "random", "solverfit", "unknown"]
SFK = {"sb": (0.089, 0.37, 0.54), "vslimp": (0.0, 0.656, 0.344), "vs2": (0.373, 0.456, 0.17), "vs4": (0.649, 0.263, 0.088)}
FLOOR = 1e-3


def _replay(hist):
    """Yield (index, seat, street, kind, amount, pot, to_call, c_me, c_ot, mn, mx, can, nraises_pre)."""
    tot = [100, 150]
    c = [50, 100]
    last = 100
    street = 0
    out = []
    for (st, seat, kind, amt) in hist:
        if st != street:
            street = st
            c = [0, 0]
            last = 100
        ot = 1 - seat
        to_call = c[ot] - c[seat]
        st_me, st_ot = 3000 - tot[seat], 3000 - tot[ot]
        mx = c[seat] + st_me
        can = st_ot > 0 and mx > c[ot]
        if can:
            mx = min(mx, c[ot] + st_ot, c[ot] + tot[0] + tot[1] + to_call)
            mn = min(c[ot] + last, mx)
        else:
            mn = mx = 0
        out.append((seat, st, kind, amt, tot[0] + tot[1], to_call, c[seat], c[ot], mn, mx, can))
        if kind in ("call", "check"):
            pay = min(to_call, st_me)
            c[seat] += pay
            tot[seat] += pay
        elif kind in ("bet", "raise"):
            if amt - c[ot] >= last:
                last = amt - c[ot]
            tot[seat] += amt - c[seat]
            c[seat] = amt
    return out


def _clamp(x, mn, mx):
    return int(max(mn, min(x, mx)))


class Bot:
    name = "g2log-solver"

    def __init__(self):
        self.ll = {m: 0.0 for m in MODELS}
        self.ll["unknown"] = math.log(0.2)  # mild prior towards a known archetype
        self.hid = None
        self.mine = []
        self.nhands = 0

    # ------------------------------------------------------------ classifier
    def arch(self):
        best = max(self.ll, key=self.ll.get)
        vals = sorted(self.ll.values(), reverse=True)
        if best == "unknown" or vals[0] - vals[1] < math.log(20):
            return UNKNOWN_TABLE
        return best

    def _size_lik(self, m, s):
        seat, st, kind, amt, pot, to_call, c_me, c_ot, mn, mx, can = s
        rng = max(mx - mn, 0) + 1
        if m == "random":
            return 1.0 / rng
        if m == "solverfit":
            if st == 0 and c_ot == 100 and c_me in (50, 100):
                return 0.95 if (abs(amt - 250) <= 2 or amt == mx) else FLOOR
            m = "unknown"
        if m == "unknown":
            cands = [mn, mx] + [c_ot + f * (pot + to_call) for f in (0.33, 0.5, 0.66, 0.75, 1.0)]
            if st == 0:
                cands += [c_ot * 2, c_ot * 2.5, c_ot * 3, c_ot * 3.5, c_ot * 4]
            tol = max(2.0, 0.01 * pot)
            near = any(abs(amt - x) <= tol for x in cands)
            return 0.8 * near / len(cands) + 0.2 / rng
        if m == "potodds":
            exp = _clamp(c_ot + 0.75 * (pot + to_call), mn, mx)
        else:
            p = STY[m]
            if st == 0:
                if seat == 0 and c_ot == 100 and c_me == 50:
                    exp = p[5]
                elif c_ot == 100 and c_me == 100:
                    exp = _clamp(350, mn, mx)
                else:
                    exp = None
            else:
                exp = _clamp(pot * p[6], mn, mx) if to_call == 0 else _clamp(c_ot * 3, mn, mx)
            if st == 0 and exp is None:
                e1 = _clamp(c_ot * 3, mn, mx)
                e2 = mx if c_ot > 1000 else _clamp(c_ot * 2.3, mn, mx)
                return 1.0 if (abs(amt - e1) <= 2 or abs(amt - e2) <= 2) else FLOOR
        return 1.0 if abs(amt - exp) <= 2 else FLOOR

    def _kind_lik(self, m, s, first_ctx):
        """Likelihood of the opponent's first preflop action kind."""
        seat, st, kind, amt, pot, to_call, c_me, c_ot, mn, mx, can = s
        k = "r" if kind in ("bet", "raise") else ("f" if kind == "fold" else "c")
        if m == "unknown":
            return 1.0 / 3
        if m == "solverfit":
            if first_ctx == "vsopen":
                pr = SFK["vs2" if c_ot <= 300 else "vs4"]
            else:
                pr = SFK[first_ctx]
            return max({"f": pr[0], "c": pr[1], "r": pr[2]}[k], FLOOR)
        if m == "random":
            if to_call:
                if can:
                    return {"r": 0.3, "f": 0.25, "c": 0.45}[k]
                return {"r": 0.0, "f": 0.55, "c": 0.45}[k] or FLOOR
            return {"r": 0.3, "c": 0.7, "f": FLOOR}[k] if can else 1.0
        if m == "potodds":
            if first_ctx == "sb":
                pr = {"r": 0.5, "c": 0.5, "f": 0.0}
            elif first_ctx == "vslimp":
                pr = {"r": 0.5, "c": 0.5, "f": 0.0}
            else:
                pr = {"r": 0.5, "c": 0.5, "f": 0.0}
            return max(pr[k], FLOOR)
        op, lp, iso, dfd, tb = STY[m][:5]
        if first_ctx == "sb":
            pr = {"r": op, "c": lp, "f": 1 - op - lp}
        elif first_ctx == "vslimp":
            pr = {"r": iso, "c": 1 - iso, "f": 0.0}
        else:
            pr = {"r": tb, "c": dfd - tb, "f": 1 - dfd}
        return max(pr[k], FLOOR)

    def hand_over(self, record, seat):
        hist = [(a["street"], a["seat"], a["kind"], a.get("amount", 0)) for a in record.actions
                if "seat" in a and a.get("kind") in ("fold", "check", "call", "bet", "raise")]
        self.nhands += 1
        rep = _replay(hist)
        opp = 1 - seat
        first = True
        for i, s in enumerate(rep):
            if s[0] != opp:
                continue
            if s[1] == 0 and first:
                first = False
                prev = [x for x in rep[:i]]
                if not prev:
                    ctx = "sb"
                elif len(prev) == 1 and prev[0][2] == "call":
                    ctx = "vslimp"
                elif len(prev) == 1 and prev[0][2] == "raise":
                    ctx = "vsopen"
                else:
                    ctx = None
                if ctx:
                    for m in MODELS:
                        self.ll[m] += math.log(self._kind_lik(m, s, ctx))
            if s[2] in ("bet", "raise"):
                for m in MODELS:
                    self.ll[m] += math.log(max(self._size_lik(m, s), 1e-6))

    # ------------------------------------------------------------ playing
    def act(self, v):
        if v.hand_id != self.hid:
            self.hid = v.hand_id
            self.mine = []
            self.cls = hand_class(v.hole[0], v.hole[1])
            self.pt = None
        k = self.arch()
        try:
            if v.street == 0:
                a = self._pre(v, k)
            else:
                a = self._post(v, k)
        except Exception:
            a = None
        if a is None:
            a = self._fallback(v)
            self.mine.append("?")
        return a

    def _raise(self, v, amt):
        if not v.can_raise:
            return Action("c")
        return Action("r", int(max(v.min_raise_to, min(amt, v.max_raise_to))))

    def _pre(self, v, k):
        P = T[k]["pre"]
        c = self.cls
        h = [(s, kd, a) for (st, s, kd, a) in v.history if st == 0]
        me = v.seat
        if me == 0:
            if not h:
                ch = P["sb"][c]
                self.mine.append(ch)
                if ch == "f":
                    return Action("f")
                if ch == "l":
                    return Action("c")
                return self._raise(v, 200 if ch == "L" else 400)
            if len(h) == 2 and h[1][1] == "raise":
                first = self.mine[0] if self.mine else "?"
                if first == "l":
                    ch = P["sb_vsiso"][c]
                    self.mine.append(ch)
                    if ch == "r":
                        return self._raise(v, v.min_raise_to)
                    return Action("c") if ch == "c" else Action("f")
                if first in ("L", "O"):
                    ch = P["sb_vs3_2" if first == "L" else "sb_vs3_4"][c]
                    self.mine.append(ch)
                    if ch == "f":
                        return Action("f")
                    if ch == "c":
                        return Action("c")
                    return self._raise(v, v.max_raise_to)
            if len(h) == 4 and h[3][1] == "raise" and self.mine[:2] == ["l", "r"] and "sb_vs4l" in P:
                ch = P["sb_vs4l"][c]
                self.mine.append(ch)
                return Action("c") if ch == "c" else Action("f")
            return None
        # big blind
        if len(h) == 1:
            if h[0][1] == "raise":
                ch = P["bb_vsopen"][c]
                self.mine.append(ch)
                if ch == "f":
                    return Action("f")
                if ch == "c":
                    return Action("c")
                if ch == "n":
                    return self._raise(v, v.min_raise_to)
                return self._raise(v, v.max_raise_to)
            if h[0][1] == "call":
                ch = P.get("bb_vslimp", "k" * 169)[c]
                self.mine.append(ch)
                return self._raise(v, 400) if ch == "i" else Action("c")
        if len(h) == 3 and h[2][1] == "raise":
            first = self.mine[0] if self.mine else "?"
            if first in ("3", "n"):
                ch = P["bb_vs4" if first == "3" or "bb_vs4n" not in P else "bb_vs4n"][c]
                self.mine.append(ch)
                return Action("c") if ch == "c" else Action("f")
            if first == "i" and "bb_vsisoraise" in P:
                ch = P["bb_vsisoraise"][c]
                self.mine.append(ch)
                return Action("c") if ch == "c" else Action("f")
        return None

    def _pot_type(self, v):
        h = [(s, kd, a) for (st, s, kd, a) in v.history if st == 0]
        kinds = [kd for (_, kd, _) in h]
        if v.seat == 0:
            if kinds == ["call", "check"]:
                return "L"
            if kinds == ["call", "raise", "call"]:
                return "LI"
            if kinds == ["raise", "call"]:
                return "O2" if h[0][2] <= 300 else "O4"
            if kinds == ["raise", "raise", "call"]:
                return "3C2" if h[0][2] <= 300 else "3C4"
            if kinds == ["call", "raise", "raise", "call"]:
                return "LR"
            return None
        if kinds == ["raise", "call"]:
            return "C"
        if kinds == ["call", "check"]:
            return "BL"
        if kinds == ["call", "raise", "call"]:
            return "BI"
        if kinds == ["raise", "raise", "call"]:
            return "B3n" if self.mine[:1] == ["n"] else "B3"
        return None

    def _post(self, v, k):
        pt = self._pot_type(v)
        tabs = T[k]["pf"].get(pt) if pt else None
        if not tabs:
            return None
        # abstract key of the postflop history
        npre = sum(1 for x in v.history if x[0] == 0 and x[1] == v.seat)
        mine = self.mine[npre:]
        key = []
        street = 1
        j = 0
        for (st, s, kd, a) in v.history:
            if st == 0:
                continue
            if st != street:
                key.append("/" * (st - street))
                street = st
            if s == v.seat:
                if j >= len(mine) or mine[j] == "?":
                    return None
                key.append(mine[j])
                j += 1
            else:
                key.append({"check": "k", "call": "c", "bet": "b", "raise": "r"}.get(kd, "?"))
        if street != v.street:
            key.append("/" * (v.street - street))
        row = tabs.get("".join(key))
        if row is None:
            return None
        b = self._bucket(v)
        ch = row[b]
        self.mine.append(ch)
        pot = v.pot
        if ch == "k" or ch == "c":
            return Action("c")
        if ch == "f":
            return Action("f")
        if ch == "x":
            return self._raise(v, v.max_raise_to)
        if ch in ("z", "y"):
            opp = v.committed[1 - v.seat]
            return self._raise(v, opp + (0.25 if ch == "z" else 0.5) * (pot + v.to_call))
        frac = {"m": 0.12, "t": 0.33, "h": 0.6, "p": 1.0}[ch]
        return self._raise(v, frac * pot)

    def _equity(self, v):
        b = np.array(v.board, dtype=np.int64)
        if v.street == 3:
            return float(river_strength(v.hole[0], v.hole[1], b))
        return float(equity_vs_random(v.hole[0], v.hole[1], b, 200))

    def _bucket(self, v):
        e = self._equity(v)
        ed = EDGES[v.street - 1]
        b = 0
        while b < len(ed) and e > ed[b]:
            b += 1
        return b

    def _fallback(self, v):
        if v.street == 0:
            pct = preflop_percentile(v)
            if v.to_call == 0:
                return Action("c")
            po = v.pot_odds()
            if v.to_call >= 1000:
                return Action("c") if pct < 0.12 else Action("f")
            return Action("c") if pct < 0.45 + 0.2 * (0.3 - po) else Action("f")
        e = self._equity(v)
        if v.to_call == 0:
            if e > 0.72 and v.can_raise:
                return self._raise(v, 0.6 * v.pot)
            return Action("c")
        po = v.pot_odds()
        if e > 0.88 and v.can_raise:
            return self._raise(v, v.max_raise_to)
        return Action("c") if e > po + 0.05 else Action("f")
