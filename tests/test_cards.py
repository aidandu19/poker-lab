import random

import eval7
import numpy as np

from pokerlab.cards import (card_str, class_combos, class_name, evaluate, hand_class,
                            parse_cards, river_strength)


def _e7(cards):
    return eval7.evaluate([eval7.Card(card_str(c)) for c in cards])


def test_evaluator_agrees_with_eval7_ordering():
    rng = random.Random(7)
    for _ in range(4000):
        deck = list(range(52))
        rng.shuffle(deck)
        a, b = deck[:7], deck[7:9] + deck[2:7]
        mine = np.sign(evaluate(np.array(a)) - evaluate(np.array(b)))
        ref = np.sign(_e7(a) - _e7(b))
        assert mine == ref, ([card_str(c) for c in a], [card_str(c) for c in b])


def test_known_hands():
    wheel = evaluate(np.array(parse_cards("As2d3c4h5s9dKc")))
    six_high = evaluate(np.array(parse_cards("6s2d3c4h5s9dKc")))
    assert wheel >> 20 == 4 and six_high > wheel
    assert evaluate(np.array(parse_cards("AsKsQsJsTs2d3c"))) >> 20 == 8
    assert evaluate(np.array(parse_cards("AsAdAcKsKdKc2h"))) >> 20 == 6


def test_river_strength_nuts():
    board = np.array(parse_cards("AsKsQsJs2d"))
    h = parse_cards("Ts3c")
    assert river_strength(h[0], h[1], board) == 1.0


def test_hand_classes_cover_1326():
    seen = {}
    for a in range(52):
        for b in range(a + 1, 52):
            seen.setdefault(hand_class(a, b), 0)
            seen[hand_class(a, b)] += 1
    assert len(seen) == 169 and sum(seen.values()) == 1326
    for k, v in seen.items():
        assert len(class_combos(k)) == v
        for a, b in class_combos(k):
            assert hand_class(a, b) == k
    assert class_name(0) == "AA" and class_name(1) == "AKs" and class_name(13) == "AKo"
