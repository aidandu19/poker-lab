"""Starting point for an arena bot. Copy it, rename the class's `name`, change `act`.

Rules of the seat: one file, `class Bot` with `act(self, view) -> Action`.
Allowed imports: math, random, itertools, functools, collections, dataclasses,
typing, bisect, heapq, statistics, numpy, pokerlab.cards, pokerlab.engine,
pokerlab.lab.api. No files, no network, no introspection. About 8 ms per
decision on average (a time bank), 30 s to import.
"""
from pokerlab.engine import Action
from pokerlab.lab.api import equity, preflop_percentile, pot_size_raise_to


class Bot:
    name = "Template"

    def act(self, view):
        if view.street == 0:
            strength = 1.0 - preflop_percentile(view)      # 1.0 = aces
        else:
            strength = equity(view, samples=150)
        if view.can_raise and strength > 0.75:
            return Action("r", pot_size_raise_to(view, 0.75))
        if view.to_call == 0:
            return Action("c")
        return Action("c") if strength > view.pot_odds() + 0.05 else Action("f")
