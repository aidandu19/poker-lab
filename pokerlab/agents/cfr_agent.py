"""The solver bot: plays the MCCFR average strategy on the abstract tree.

Real bets are mapped onto the abstract menu with the pseudo-harmonic
translation of Ganzfried and Sandholm (2013); if the hand walks off the
tree the agent falls back to a tight-aggressive rule set and says so in
its explanation.
"""
from __future__ import annotations

import numpy as np

from ..engine import BB, SB, Action, View
from ..solver import mccfr
from ..solver.abstraction import bucket_for
from ..solver.tree import CALL, CHANCE, DECISION, FOLD, RAISE, STACK
from .styles import StyleAgent

_CACHE = {}


def _load(path):
    if path not in _CACHE:
        _CACHE[path] = mccfr.load(path)
    return _CACHE[path]


def harmonic_prob_low(a: float, b: float, x: float) -> float:
    """Probability of mapping bet fraction x to the smaller size a (a <= x <= b)."""
    return ((b - x) * (1 + a)) / ((b - a) * (1 + x))


class CFRAgent:
    def __init__(self, name="Solver (CFR)", path=mccfr.DATA / "hunl_policy.npz", seed=0):
        self.name = name
        self.tree, self.policy, self.edges, self.iters = _load(str(path))
        self.rng = np.random.default_rng(seed)
        self.fallback = StyleAgent("tag", seed=seed + 1)
        self.off_tree = 0
        self.decisions = 0

    # abstract raise fraction of the pot-after-call at a node
    def _abs_frac(self, node, k):
        t = self.tree
        me = t.player[node]
        c_me = t.c0[node] if me == 0 else t.c1[node]
        c_op = t.c1[node] if me == 0 else t.c0[node]
        pot = t.t0[node] + t.t1[node]
        to = t.act_to[node, k]
        t_me = t.t0[node] if me == 0 else t.t1[node]
        if t_me + (to - c_me) >= STACK:
            return 1e9
        return (to - c_op) / (pot + (c_op - c_me))

    def _walk(self, v: View):
        """Follow the real action history down the abstract tree."""
        t = self.tree
        node = 0
        c = [SB, BB]
        tot = [SB, BB]
        street = 0
        for (st, seat, kind, amount) in v.history:
            if st != street:
                c = [0, 0]
                street = st
            while t.kind[node] == CHANCE or (t.kind[node] == DECISION and t.street[node] < st):
                if t.kind[node] != CHANCE:
                    return None
                node = t.child[node, 0]
            if t.kind[node] != DECISION or t.player[node] != seat:
                return None
            na = t.nact[node]
            kinds = t.act_kind[node, :na]
            if kind == "fold":
                return None
            if kind in ("check", "call"):
                k = int(np.where(kinds == CALL)[0][0])
                pay = amount
                c[seat] += pay
                tot[seat] += pay
            else:
                pot = tot[0] + tot[1]
                to_call = c[1 - seat] - c[seat]
                allin = tot[seat] + (amount - c[seat]) >= STACK
                x = 1e9 if allin else (amount - c[1 - seat]) / (pot + to_call)
                ks = [int(i) for i in np.where(kinds == RAISE)[0]]
                if not ks:
                    k = int(np.where(kinds == CALL)[0][0])
                else:
                    fr = [self._abs_frac(node, i) for i in ks]
                    k = ks[-1]
                    if x <= fr[0]:
                        k = ks[0]
                    else:
                        for j in range(len(ks) - 1):
                            if fr[j] <= x <= fr[j + 1]:
                                if fr[j + 1] >= 1e9:
                                    lo, hi = fr[j], 4.0
                                    x2 = min(x, hi)
                                else:
                                    lo, hi, x2 = fr[j], fr[j + 1], x
                                p = harmonic_prob_low(lo, hi, x2)
                                k = ks[j] if self.rng.random() < p else ks[j + 1]
                                break
                pay = amount - c[seat]
                c[seat] = amount
                tot[seat] += pay
            node = t.child[node, k]
        while t.kind[node] == CHANCE:
            node = t.child[node, 0]
        if t.kind[node] != DECISION or t.street[node] != v.street or t.player[node] != v.seat:
            return None
        return node

    def _label(self, node, k):
        t = self.tree
        ak = t.act_kind[node, k]
        if ak == FOLD:
            return "fold"
        if ak == CALL:
            me = t.player[node]
            to_call = (t.c1[node] - t.c0[node]) if me == 0 else (t.c0[node] - t.c1[node])
            return "call" if to_call > 0 else "check"
        f = self._abs_frac(node, k)
        if f >= 1e9:
            return "all-in"
        if t.street[node] == 0:
            return f"raise to {t.act_to[node, k] / BB:g}bb"
        return f"{'bet' if max(t.c0[node], t.c1[node]) == 0 else 'raise'} {f:.0%} pot"

    def act(self, v: View) -> Action:
        self.decisions += 1
        node = self._walk(v)
        if node is None:
            self.off_tree += 1
            a = self.fallback.act(v)
            a.note = {"agent": self.name, "why": "off the abstract tree: rule-based fallback"}
            return a
        t = self.tree
        b = bucket_for(v.hole, np.array(v.board, np.int64), self.edges)
        if isinstance(b, tuple):
            b, strength = b
        else:
            strength = None
        na = t.nact[node]
        probs = self.policy[t.info_base[node] + b, :na].astype(np.float64)
        probs = probs / probs.sum()
        k = int(self.rng.choice(na, p=probs))
        mix = [{"action": self._label(node, i), "p": round(float(probs[i]), 3)} for i in range(na)]
        note = {"agent": self.name, "bucket": int(b), "mix": mix, "chose": self._label(node, k)}
        if strength is not None:
            note["strength"] = round(strength, 3)
        ak = t.act_kind[node, k]
        if ak == FOLD:
            return Action("f", 0, note)
        if ak == CALL or not v.can_raise:
            return Action("c", 0, note)
        f = self._abs_frac(node, k)
        if f >= 1e9:
            return Action("r", v.max_raise_to, note)
        if v.street == 0:
            # preflop sizes are in bb; scale by the real opponent bet when re-raising
            opp = v.committed[1 - v.seat]
            abs_opp = t.c1[node] if t.player[node] == 0 else t.c0[node]
            target = t.act_to[node, k] * (opp / abs_opp if abs_opp else 1)
        else:
            target = v.committed[1 - v.seat] + f * (v.pot + v.to_call)
        return Action("r", int(min(max(target, v.min_raise_to), v.max_raise_to)), note)

    def hand_over(self, rec, seat):
        pass
