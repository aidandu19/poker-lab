"""g1-solver: preflop CFR+ solution (169 classes) + single-street bucket-game
CFR+ tables postflop, solved offline for Ante Up. Rules fill the gaps."""
import random
from bisect import bisect_left

import numpy as np

from pokerlab.cards import hand_class, equity_vs_random, river_strength
from pokerlab.engine import Action

#@@TABLES@@

RESPECT = 0.30
MS_SPRS = [0.6, 1.5, 3.5, 9.0]
MS = [MS_0_6, MS_1_5, MS_3_5, MS_9]
MS_NB = 14
ENC = "abcdefghijklmnopqrstu"
LAB = {"k": "k", "c": "c", "f": "f", "r": "r", "h": "b0.5", "p": "b1"}      # range-narrowing: exponent bump per earlier-street opp aggression


def _pct(street, eq):
    q = CDF[street]
    i = bisect_left(q, eq)
    if i <= 0:
        return 0.0
    if i >= len(q):
        return 1.0
    lo, hi = q[i - 1], q[i]
    f = (eq - lo) / (hi - lo) if hi > lo else 0.5
    return ((i - 1) + f) / (len(q) - 1)


class Bot:
    name = "g1-solver"

    def __init__(self):
        self.rng = random.Random(20261224)

    def _pick(self, labels, row):
        tot = sum(row)
        if tot <= 0:
            return labels[0]
        r = self.rng.random() * tot
        for lab, w in zip(labels, row):
            r -= w
            if r < 0:
                return lab
        return labels[-1]

    # ---------------- preflop ----------------
    def _pf_node(self, view):
        node = ""
        for (st, seat, kind, amt) in view.history:
            if st != 0:
                break
            if node not in PF:
                return None
            labels = PF[node][0]
            if kind in ("call", "check"):
                if node == "" and seat == 0:
                    node = "l"
                    continue
                return None
            if kind == "fold":
                return None
            rl = [l for l in labels if l[0] == "r"]
            if not rl:
                return None
            best = min(rl, key=lambda l: abs(int(l[1:]) - amt))
            node = node + best
        return node if node in PF else None

    def _preflop(self, view):
        node = self._pf_node(view)
        cls = hand_class(view.hole[0], view.hole[1])
        if node is None:
            return self._fallback(view, None)
        labels, rows = PF[node]
        lab = self._pick(labels, rows[cls])
        if lab == "f":
            return Action("f") if view.to_call > 0 else Action("c")
        if lab == "c":
            return Action("c")
        amt = int(lab[1:])
        if not view.can_raise:
            return Action("c")
        if amt >= 2950:
            amt = view.max_raise_to
        return Action("r", int(min(max(amt, view.min_raise_to), view.max_raise_to)))

    # ---------------- postflop ----------------
    def _strength(self, view, post_aggr=True):
        b = np.array(view.board, dtype=np.int64)
        h0, h1 = view.hole
        if view.street == 3:
            x = float(river_strength(h0, h1, b))
        else:
            x = _pct(view.street, float(equity_vs_random(h0, h1, b, 160)))
        n = 0
        for (st, seat, kind, amt) in view.history:
            if post_aggr and 0 < st < view.street and seat != view.seat and kind in ("bet", "raise"):
                n += 1
        # opponent's preflop 3-bet+ narrows range too
        pf_r = sum(1 for (st, seat, kind, amt) in view.history
                   if st == 0 and seat != view.seat and kind == "raise")
        if pf_r >= 2 or (pf_r >= 1 and view.seat == 0):
            n += 1
        return min(max(x, 0.0), 1.0) ** (1.0 + RESPECT * n)

    def _ms_key(self, view):
        """Full postflop history in the multi-street tree's notation + flop SPR index."""
        key = ""
        street = 1
        pot = None
        c = [0, 0]
        flop_pot = None
        flop_eff = None
        # reconstruct pot at flop start from the preflop history
        tot = [100, 150]
        sc = [50, 100]
        for (st, seat, kind, amt) in view.history:
            if st == 0:
                if kind == "call":
                    tot[seat] += amt; sc[seat] += amt
                elif kind in ("bet", "raise"):
                    tot[seat] += amt - sc[seat]; sc[seat] = amt
        flop_pot = tot[0] + tot[1]
        flop_eff = 3000 - max(tot)
        pot = flop_pot
        first = True
        for (st, seat, kind, amt) in view.history:
            if st == 0:
                continue
            if st != street:
                key += "/"
                street = st
                c = [0, 0]
                first = True
            if kind == "check":
                key += "k"
            elif kind == "call":
                key += "c"; pot += amt; c[seat] += amt
            elif kind == "bet":
                frac = amt / max(pot, 1)
                key += "b0.5" if frac < 0.72 else "b1"
                pot += amt; c[seat] = amt
            elif kind == "raise":
                key += "r"; pot += amt - c[seat]; c[seat] = amt
            first = False
        if street != view.street:
            key += "/"
        spr = flop_eff / max(flop_pot, 1)
        si = min(range(len(MS_SPRS)), key=lambda i: abs(np.log(MS_SPRS[i]) - np.log(max(spr, 0.05))))
        return key, si

    def _post_key(self, view):
        cur = [h for h in view.history if h[0] == view.street]
        pot_start = view.pot - sum(view.committed)
        hist = ""
        pot = pot_start
        c = [0, 0]
        for (st, seat, kind, amt) in cur:
            if kind == "check":
                if hist == "":
                    hist = "k"
            elif kind == "call":
                pot += amt
                c[seat] += amt
            elif kind == "bet":
                frac = amt / max(pot, 1)
                hist += "b0.5" if frac < 0.72 else "b1"
                pot += amt
                c[seat] = amt
            elif kind == "raise":
                hist += "r"
                pot += amt - c[seat]
                c[seat] = amt
        eff = min(view.stacks[0] + view.committed[0], view.stacks[1] + view.committed[1])
        spr = eff / max(pot_start, 1)
        si = min(range(len(SPRS)), key=lambda i: abs(np.log(SPRS[i]) - np.log(max(spr, 0.05))))
        return hist, si

    def _postflop(self, view):
        key, msi = self._ms_key(view)
        tab = MS[msi]
        if key in tab:
            x = self._strength(view, False)
            labs, rows = tab[key]
            n = len(labs)
            b = min(MS_NB - 1, int(x * MS_NB))
            row = [ENC.index(ch) for ch in rows[b * n:(b + 1) * n]]
            lab = LAB[self._pick(labs, row)]
            return self._do(view, lab)
        x = self._strength(view)
        hist, si = self._post_key(view)
        tab = POST[(view.street, si)]
        if hist not in tab:
            # walked off the tree (e.g. many raises): fall back
            return self._fallback(view, x)
        labels, rows = tab[hist]
        b = min(NB - 1, int(x * NB))
        lab = self._pick(labels, rows[b])
        return self._do(view, lab)

    def _do(self, view, lab):
        if lab == "f":
            return Action("f") if view.to_call > 0 else Action("c")
        if lab in ("k", "c"):
            return Action("c")
        if not view.can_raise:
            return Action("c")
        if lab == "r":
            return Action("r", view.max_raise_to)
        frac = float(lab[1:])
        target = view.committed[1 - view.seat] + frac * (view.pot + view.to_call)
        return Action("r", int(min(max(target, view.min_raise_to), view.max_raise_to)))

    def _fallback(self, view, x):
        if x is None:
            cls = hand_class(view.hole[0], view.hole[1])
            # premium-ish classes: pairs TT+, AK, AQs
            row, col = divmod(cls, 13)
            strong = (row == col and row <= 4) or (row <= 1 and col <= 1) or (row == 0 and col == 2)
            if strong and view.can_raise:
                return Action("r", view.max_raise_to)
            if strong:
                return Action("c")
            return Action("f") if view.to_call > view.pot * 0.25 else Action("c")
        po = view.pot_odds()
        if view.to_call == 0:
            return Action("c")
        if x > 0.93 and view.can_raise:
            return Action("r", view.max_raise_to)
        return Action("c") if x > po + 0.25 else Action("f")

    def act(self, view):
        if view.street == 0:
            return self._preflop(view)
        return self._postflop(view)
