import numpy as np

from pokerlab.cards import parse_cards
from pokerlab.engine import BB, Action, play_hand


class Script:
    def __init__(self, name, moves):
        self.name, self.moves = name, list(moves)

    def act(self, view):
        return self.moves.pop(0) if self.moves else Action("c")


def deck(s):
    return parse_cards(s)


def test_fold_preflop_loses_small_blind():
    r = play_hand([Script("a", [Action("f")]), Script("b", [])], deck("AsKsQdJd2c3c4h5h6h"))
    assert r.payoff == (-50, 50)


def test_check_down_showdown_and_zero_sum():
    r = play_hand([Script("a", []), Script("b", [])], deck("AsAdKcKd2c7h9sJdQc"))
    assert r.showdown and r.payoff == (100, -100)


def test_all_in_and_call():
    r = play_hand([Script("a", [Action("r", 10_000)]), Script("b", [Action("c")])],
                  deck("AsAdKcKd2c7h9sJdQc"))
    assert r.payoff == (10_000, -10_000)


def test_min_raise_rules():
    seen = {}

    class Spy(Script):
        def act(self, view):
            seen.setdefault(view.street, []).append((view.min_raise_to, view.max_raise_to))
            return super().act(view)

    play_hand([Spy("a", [Action("r", 300)]), Spy("b", [Action("r", 50)])],
              deck("AsAdKcKd2c7h9sJdQc"))
    # SB opens to 300 (raise of 200), so BB's min re-raise is to 500
    assert seen[0][1][0] == 500
    assert seen[0][0] == (200, 10_000)


def test_random_hands_zero_sum():
    rng = np.random.default_rng(1)

    class Rand:
        name = "r"

        def act(self, v):
            x = rng.random()
            if x < 0.15:
                return Action("f")
            if x < 0.6 or not v.can_raise:
                return Action("c")
            return Action("r", int(rng.integers(v.min_raise_to, v.max_raise_to + 1)))

    for i in range(3000):
        r = play_hand([Rand(), Rand()], rng.permutation(52)[:9])
        assert sum(r.payoff) == 0
        assert max(abs(p) for p in r.payoff) <= 100 * BB
