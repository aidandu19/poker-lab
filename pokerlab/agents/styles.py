"""Style agents: parametric bots for well-documented playing archetypes.

These are archetypes from public poker strategy writing (the tight-aggressive
school, loose-aggressive heads-up play, the passive "calling station" and
the hyper-aggressive "maniac"), not imitations of any real player. Each is
a handful of numbers, so the tournament can ask a clean question: which
*style parameters* make money, against whom, and with how much variance.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..cards import class_name, equity_vs_random
from ..engine import BB, Action, View
from ..solver.abstraction import CLASS_LUT
from ..solver.equity_matrix import load as load_eq

_E, _W = load_eq()
_EQ_RANDOM = (_W * _E).sum(1) / _W.sum(1)
_order = np.argsort(-_EQ_RANDOM)
_combos = np.array([6 if class_name(i)[0] == class_name(i)[1] and len(class_name(i)) == 2
                    else (4 if class_name(i).endswith("s") else 12) for i in range(169)])
_cum = np.cumsum(_combos[_order]) / 1326.0
PREFLOP_PCT = np.empty(169)
PREFLOP_PCT[_order] = _cum          # 0.0x = premium, 1.0 = worst


def preflop_percentile(hole) -> float:
    return float(PREFLOP_PCT[CLASS_LUT[hole[0], hole[1]]])


@dataclass(frozen=True)
class Style:
    name: str
    blurb: str
    open_pct: float          # SB raise-first-in share of hands
    limp_pct: float          # SB limp share (beyond open range)
    iso_pct: float           # BB raise vs a limp
    defend_pct: float        # BB continue vs an open
    threebet_pct: float
    fourbet_pct: float
    call3_pct: float
    open_size: float = 2.5   # bb
    cbet: float = 0.6        # bet when checked to with air, flop
    bluff: float = 0.2       # bluff frequency when checked to on later streets
    value_thr: float = 0.65  # equity needed to value-bet
    raise_thr: float = 0.82  # equity needed to raise a bet
    call_margin: float = 0.05  # equity over pot odds needed to call
    bet_frac: float = 0.66   # bet size, share of pot
    bluff_raise: float = 0.04
    respect: float = 0.06    # equity discount per opponent bet/raise this hand


STYLES = {
    "nit": Style("Nit", "Old-school rock: plays a narrow range, rarely bluffs, folds to pressure.",
                 0.32, 0.0, 0.12, 0.35, 0.05, 0.02, 0.06, 3.0, cbet=0.35, bluff=0.05,
                 value_thr=0.70, raise_thr=0.88, call_margin=0.10, bet_frac=0.6, bluff_raise=0.0,
                 respect=0.09),
    "tag": Style("TAG", "Tight-aggressive: the solid-regular school. Raises or folds, c-bets, "
                 "value-bets thin, bluffs with a plan.",
                 0.62, 0.0, 0.30, 0.62, 0.12, 0.05, 0.12, 2.5, cbet=0.62, bluff=0.22,
                 value_thr=0.64, raise_thr=0.83, call_margin=0.04, bet_frac=0.66,
                 bluff_raise=0.04, respect=0.06),
    "lag": Style("LAG", "Loose-aggressive heads-up specialist: raises most buttons, "
                 "3-bets light, fires multiple barrels.",
                 0.85, 0.0, 0.45, 0.78, 0.20, 0.09, 0.20, 2.5, cbet=0.78, bluff=0.38,
                 value_thr=0.60, raise_thr=0.78, call_margin=0.02, bet_frac=0.75,
                 bluff_raise=0.10, respect=0.04),
    "station": Style("Calling station", "Passive and sticky: limps, calls too much, rarely "
                     "raises without a monster.",
                     0.20, 0.60, 0.05, 0.85, 0.03, 0.01, 0.40, 2.0, cbet=0.25, bluff=0.05,
                     value_thr=0.75, raise_thr=0.92, call_margin=-0.12, bet_frac=0.5,
                     bluff_raise=0.0, respect=0.02),
    "maniac": Style("Maniac", "Hyper-aggressive: raises nearly everything, overbets, "
                    "bluffs relentlessly.",
                    0.97, 0.0, 0.75, 0.9, 0.40, 0.25, 0.4, 3.5, cbet=0.92, bluff=0.6,
                    value_thr=0.55, raise_thr=0.70, call_margin=0.0, bet_frac=1.2,
                    bluff_raise=0.22, respect=0.02),
}


class StyleAgent:
    def __init__(self, style: Style | str, seed: int = 0, equity_samples: int = 300):
        self.style = STYLES[style] if isinstance(style, str) else style
        self.name = self.style.name
        self.rng = np.random.default_rng(seed)
        self.samples = equity_samples

    # -- helpers -------------------------------------------------------------
    def _raise_to(self, v: View, target: float) -> Action:
        amt = int(min(max(target, v.min_raise_to), v.max_raise_to))
        return Action("r", amt)

    def _opp_aggression(self, v: View) -> int:
        return sum(1 for (_, s, k, _) in v.history if s != v.seat and k in ("bet", "raise"))

    def equity(self, v: View) -> float:
        board = np.array(v.board, dtype=np.int64)
        return float(equity_vs_random(v.hole[0], v.hole[1], board, self.samples))

    def note(self, **kw):
        return {"agent": self.name, **kw}

    # -- policy --------------------------------------------------------------
    def act(self, v: View) -> Action:
        if v.street == 0:
            return self._preflop(v)
        return self._postflop(v)

    def _preflop(self, v: View) -> Action:
        s = self.style
        pct = preflop_percentile(v.hole)
        raises = sum(1 for (_, _, k, _) in v.history if k == "raise")
        opp_c = v.committed[1 - v.seat]
        n = self.note(hand_pct=round(pct, 3))
        if v.seat == 0 and not v.history:                       # SB first in
            if pct < s.open_pct and v.can_raise:
                return Action("r", int(s.open_size * BB), {**n, "why": "in opening range"})
            if pct < s.open_pct + s.limp_pct:
                return Action("c", 0, {**n, "why": "limp range"})
            return Action("f", 0, {**n, "why": "outside range"})
        if v.to_call == 0:                                      # BB vs limp
            if pct < s.iso_pct and v.can_raise:
                return self._raise_to(v, 3.5 * BB)
            return Action("c")
        # facing a raise
        big = opp_c >= 25 * BB
        if raises <= 1 and not big:
            if pct < s.threebet_pct and v.can_raise:
                return self._raise_to(v, opp_c * 3)
            if pct < s.defend_pct:
                return Action("c", 0, {**n, "why": "defend"})
            return Action("f", 0, {**n, "why": "fold to open"})
        if pct < s.fourbet_pct and v.can_raise:
            return self._raise_to(v, v.max_raise_to if opp_c > 10 * BB else opp_c * 2.3)
        if pct < s.call3_pct * (0.6 if big else 1.0):
            return Action("c", 0, {**n, "why": "call the re-raise"})
        return Action("f", 0, {**n, "why": "fold to re-raise"})

    def _postflop(self, v: View) -> Action:
        s = self.style
        eq_raw = self.equity(v)
        eq = eq_raw - s.respect * self._opp_aggression(v)
        r = self.rng.random()
        n = self.note(equity=round(eq_raw, 3), adj_equity=round(eq, 3))
        if v.to_call == 0:
            if eq > s.value_thr and v.can_raise:
                return self._raise_to(v, v.pot * s.bet_frac)
            freq = s.cbet if v.street == 1 else s.bluff
            if r < freq and v.can_raise and eq < s.value_thr:
                return Action("r", int(min(max(v.pot * s.bet_frac, v.min_raise_to),
                                       v.max_raise_to)), {**n, "why": "bluff / c-bet"})
            return Action("c", 0, {**n, "why": "check"})
        po = v.pot_odds()
        if eq > s.raise_thr and v.can_raise:
            return self._raise_to(v, v.committed[1 - v.seat] * 3)
        if eq > po + s.call_margin:
            return Action("c", 0, {**n, "pot_odds": round(po, 3), "why": "priced in"})
        if r < s.bluff_raise and v.can_raise:
            return self._raise_to(v, v.committed[1 - v.seat] * 3)
        return Action("f", 0, {**n, "pot_odds": round(po, 3), "why": "not enough equity"})

    def hand_over(self, rec, seat):
        pass


def variant(base: str, name: str, **changes) -> Style:
    return replace(STYLES[base], name=name, **changes)
