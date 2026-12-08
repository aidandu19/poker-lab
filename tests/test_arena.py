import numpy as np

from pokerlab.agents.styles import StyleAgent
from pokerlab.arena import bankroll_for, duplicate_match, risk_of_ruin


def test_self_play_is_zero_in_duplicate():
    # identical deterministic-ish agents with the same seed: duplicate sums cancel exactly
    r = duplicate_match(lambda: StyleAgent("nit", seed=1), lambda: StyleAgent("nit", seed=1),
                        pairs=300, seed=3)
    assert abs(r.bb100) < r.ci95 + 5
    assert r.sd_dup < r.sd_hand


def test_tag_beats_station_with_ci():
    r = duplicate_match(lambda: StyleAgent("tag", seed=1), lambda: StyleAgent("station", seed=2),
                        pairs=1500, seed=5)
    assert r.bb100 - r.ci95 > 0, r.summary()


def test_risk_of_ruin_math():
    b = bankroll_for(0.05, 10, ruin=0.05)
    assert abs(risk_of_ruin(0.05, 10, b) - 0.05) < 1e-9
    assert risk_of_ruin(-0.1, 10, 1e6) == 1.0
