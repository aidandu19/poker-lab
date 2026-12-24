"""Duplicate matches, win rates with confidence intervals, and the
"how many hands to tell skill from luck" calculation.

Duplicate format: every deck is played twice with the seats swapped, so
both bots see the same cards from the same seat. Card luck largely cancels
in the sum of the pair, which shrinks the standard deviation and with it
the sample needed to trust a result. Fund analysts face the same problem:
a track record is a noisy estimate of skill, and the noise decides how
long a record must be before it means anything.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .engine import BB, STANDARD, Rules, play_hand


@dataclass
class MatchResult:
    a: str
    b: str
    pairs: int
    pair_bb: np.ndarray = field(repr=False)     # A's bb per duplicate pair (2 hands)
    hand_bb: np.ndarray = field(repr=False)     # A's bb per hand, single-hand series
    samples: list = field(default_factory=list, repr=False)

    @property
    def bb100(self) -> float:
        return float(self.pair_bb.mean() / 2 * 100)

    @property
    def ci95(self) -> float:
        return float(1.96 * self.pair_bb.std(ddof=1) / math.sqrt(self.pairs) / 2 * 100)

    @property
    def sd_hand(self) -> float:
        """Standard deviation of one hand, bb (what a non-duplicate player sees)."""
        return float(self.hand_bb.std(ddof=1))

    @property
    def sd_dup(self) -> float:
        """Standard deviation per hand implied by duplicate pairs, bb."""
        return float(self.pair_bb.std(ddof=1) / math.sqrt(2))

    def hands_to_significance(self, duplicate: bool, z: float = 1.96) -> float:
        """Hands needed before a 95% interval excludes zero at this edge."""
        edge = abs(self.bb100) / 100
        if edge == 0:
            return math.inf
        sd = self.sd_dup if duplicate else self.sd_hand
        return (z * sd / edge) ** 2

    def summary(self) -> dict:
        return {"a": self.a, "b": self.b, "pairs": self.pairs, "hands": 2 * self.pairs,
                "bb100": round(self.bb100, 2), "ci95": round(self.ci95, 2),
                "sd_hand": round(self.sd_hand, 2), "sd_dup": round(self.sd_dup, 2),
                "hands_needed_plain": _r(self.hands_to_significance(False)),
                "hands_needed_dup": _r(self.hands_to_significance(True))}


def _r(x):
    return None if not math.isfinite(x) else int(round(x))


def duplicate_match(make_a, make_b, pairs: int, seed: int = 0, keep_samples: int = 0,
                    stack: int | None = None, rules: Rules = STANDARD) -> MatchResult:
    """make_a / make_b build fresh agents (so learning agents start clean).

    The same A and B objects play both seatings, as in a real duplicate
    match where one opponent sits across the whole time."""
    a, b = make_a(), make_b()
    rng = np.random.default_rng(seed)
    pair = np.empty(pairs)
    hand = np.empty(2 * pairs)
    samples = []
    for i in range(pairs):
        deck = rng.permutation(52)[:9]
        r1 = play_hand([a, b], deck, stack, hand_id=2 * i, rules=rules)
        r2 = play_hand([b, a], deck, stack, hand_id=2 * i + 1, rules=rules)
        x1, x2 = r1.payoff[0] / BB, r2.payoff[1] / BB
        pair[i] = x1 + x2
        hand[2 * i], hand[2 * i + 1] = x1, x2
        if len(samples) < keep_samples:
            samples.append(r1.to_json())
            samples.append(r2.to_json())
    return MatchResult(a.name, b.name, pairs, pair, hand, samples)


# ---- bankroll and risk of ruin -------------------------------------------

def risk_of_ruin(edge_bb: float, sd_bb: float, bankroll_bb: float) -> float:
    """Classic diffusion approximation: P(ever losing the bankroll) = exp(-2 mu B / s^2)."""
    if edge_bb <= 0:
        return 1.0
    return float(math.exp(-2 * edge_bb * bankroll_bb / sd_bb ** 2))


def bankroll_for(edge_bb: float, sd_bb: float, ruin: float = 0.05) -> float:
    if edge_bb <= 0:
        return math.inf
    return -math.log(ruin) * sd_bb ** 2 / (2 * edge_bb)


def bootstrap_paths(hand_bb: np.ndarray, hands: int, paths: int, seed: int = 0,
                    block: int = 1) -> np.ndarray:
    """Resample a bot's own hand results into many possible futures (cumulative bb)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(hand_bb), size=(paths, hands))
    return np.cumsum(hand_bb[idx], axis=1)


def max_drawdown(path: np.ndarray) -> float:
    peak = np.maximum.accumulate(path)
    return float((peak - path).max())
