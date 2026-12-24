"""The arena's game variants.

Ante Up is the variant the agents are given. It is chosen to make prepared
work go stale, which is the point of No Limit's "a version of poker none of
them had seen before": stacks are shallow (30bb, so the 100bb solver's tree
mostly does not apply), antes widen every range, and pot-limit betting stops
the preflop all-in shove that dominates shallow no-limit play.
"""
from ..engine import BB, STANDARD, Rules

ANTE_UP = Rules(name="Ante Up", stack_bb=30, ante=BB // 2, pot_limit=True)

VARIANTS = {"ante-up": ANTE_UP, "standard": STANDARD}
