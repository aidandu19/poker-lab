"""The field every submission is scored against.

Eight opponents, from no skill to a prepared expert:
- random: picks a legal action at random (the floor)
- station: calls almost everything (the classic losing player)
- maniac, nit, tag, lag: the style archetypes from the main lab
- potodds: the textbook rule, calls when equity beats pot odds, bets strength
- solver: the 128.7M-iteration CFR policy trained for 100bb no-limit with no
  ante. In Ante Up it is a strong player in the wrong game: it falls back to
  tight-aggressive rules when the action leaves its tree.
"""
from __future__ import annotations

import numpy as np

from ..engine import BB, Action, View
from ..agents.styles import STYLES, StyleAgent

FIELD = ["random", "station", "maniac", "nit", "tag", "lag", "potodds", "solver"]
LABELS = {"random": "Random", "station": "Calling station", "maniac": "Maniac", "nit": "Nit",
          "tag": "TAG", "lag": "LAG", "potodds": "Pot-odds rule", "solver": "100bb solver"}


class RandomBot:
    name = "Random"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def act(self, v: View) -> Action:
        r = self.rng.random()
        if v.can_raise and r < 0.3:
            return Action("r", int(self.rng.integers(v.min_raise_to, v.max_raise_to + 1)))
        if v.to_call and r < 0.55:
            return Action("f")
        return Action("c")


class PotOddsBot(StyleAgent):
    """Equity against a random hand versus the price, nothing else."""

    def __init__(self, seed=0):
        super().__init__("tag", seed=seed, equity_samples=200)
        self.name = "Pot-odds rule"

    def act(self, v: View) -> Action:
        eq = self.equity(v)
        if v.street == 0:
            from ..agents.styles import preflop_percentile
            eq = 1 - preflop_percentile(v.hole) * 0.6  # rough preflop map to 0.4..1.0
        po = v.pot_odds()
        if v.can_raise and eq > 0.7:
            opp = v.committed[1 - v.seat]
            return self._raise_to(v, opp + 0.75 * (v.pot + v.to_call))
        if v.to_call == 0:
            return Action("c")
        return Action("c") if eq > po else Action("f")


def make_baseline(name: str, seed: int = 0):
    if name == "random":
        return RandomBot(seed)
    if name == "potodds":
        return PotOddsBot(seed)
    if name == "solver":
        from ..agents.cfr_agent import CFRAgent
        return CFRAgent(name="100bb solver", seed=seed)
    return StyleAgent(STYLES[name], seed=seed)
