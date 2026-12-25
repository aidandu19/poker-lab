"""What a bot may use, besides its own code: the View it is handed, Action,
and these helpers. Everything here is read-only maths on the bot's own cards.

    from pokerlab.engine import Action, BB
    from pokerlab.lab.api import equity, preflop_percentile, legal

    class Bot:
        name = "my bot"
        def act(self, view):
            ...
            return Action("c")            # check or call
            return Action("f")            # fold
            return Action("r", amount)    # raise/bet TO `amount` chips this street
        def hand_over(self, record, seat):   # optional; opponent cards only at showdown
            ...
"""
from __future__ import annotations

import numpy as np

from ..cards import card_str, ehs2 as _ehs2, equity_vs_random as _eq, river_strength as _rs
from ..engine import BB, SB, Action, View
from ..agents.styles import preflop_percentile as _pp

__all__ = ["equity", "ehs2", "river_strength", "preflop_percentile", "legal", "card_str",
           "Action", "BB", "SB", "pot_size_raise_to"]


def equity(view: View, samples: int = 200) -> float:
    """Chance of winning at showdown against one random hand (ties count half)."""
    return float(_eq(view.hole[0], view.hole[1], np.array(view.board, dtype=np.int64), samples))


def ehs2(view: View, runouts: int = 24, opps: int = 24) -> float:
    """Expected hand strength squared: rewards draws that can become strong (0 to 1)."""
    return float(_ehs2(view.hole[0], view.hole[1], np.array(view.board, dtype=np.int64),
                       runouts, opps))


def river_strength(view: View) -> float:
    """Exact share of opponent hands beaten on a complete board (river only)."""
    return float(_rs(view.hole[0], view.hole[1], np.array(view.board, dtype=np.int64)))


def preflop_percentile(view_or_hole) -> float:
    """0.0 = best starting hand (AA), 1.0 = worst (32o), by equity against a random hand."""
    hole = view_or_hole.hole if hasattr(view_or_hole, "hole") else view_or_hole
    return float(_pp(hole))


def legal(view: View) -> dict:
    """The legal choices right now, in chips."""
    return {"fold": view.to_call > 0, "check": view.to_call == 0, "call": view.to_call,
            "raise_min": view.min_raise_to, "raise_max": view.max_raise_to}


def pot_size_raise_to(view: View, frac: float = 1.0) -> int:
    """Chips to raise TO for a bet of `frac` x the pot after calling, clamped to legal."""
    if not view.can_raise:
        return 0
    opp = view.committed[1 - view.seat]
    target = opp + frac * (view.pot + view.to_call)
    return int(min(max(target, view.min_raise_to), view.max_raise_to))
