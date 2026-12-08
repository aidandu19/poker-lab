"""Cards, a numba-compiled 7-card hand evaluator, and hand-strength estimators.

Cards are ints 0..51: rank = c >> 2 (0 = deuce .. 12 = ace), suit = c & 3.
A hand score is an int where higher beats lower:
    category << 20 | kickers (five 4-bit ranks)
Categories: 0 high card, 1 pair, 2 two pair, 3 trips, 4 straight,
            5 flush, 6 full house, 7 quads, 8 straight flush.
"""
from __future__ import annotations

import numpy as np
from numba import njit

RANKS = "23456789TJQKA"
SUITS = "cdhs"
CATEGORY_NAMES = ["High card", "Pair", "Two pair", "Trips", "Straight",
                  "Flush", "Full house", "Quads", "Straight flush"]


def card_str(c: int) -> str:
    return RANKS[c >> 2] + SUITS[c & 3]


def parse_card(s: str) -> int:
    return RANKS.index(s[0].upper()) * 4 + SUITS.index(s[1].lower())


def parse_cards(s: str) -> list[int]:
    s = s.replace(" ", "")
    return [parse_card(s[i:i + 2]) for i in range(0, len(s), 2)]


@njit(cache=True)
def _straight_high(mask: int) -> int:
    """Highest rank of a straight in a 13-bit rank mask, or -1. Wheel -> 3."""
    for hi in range(12, 3, -1):
        need = 0x1F << (hi - 4)
        if (mask & need) == need:
            return hi
    if (mask & 0x100F) == 0x100F:  # A-2-3-4-5
        return 3
    return -1


@njit(cache=True)
def _top_bits(mask: int, n: int) -> int:
    out = 0
    got = 0
    for r in range(12, -1, -1):
        if mask >> r & 1:
            out = out << 4 | r
            got += 1
            if got == n:
                break
    while got < 5:
        out <<= 4
        got += 1
    return out


@njit(cache=True)
def evaluate(cards) -> int:
    """Score the best 5-card hand from 5-7 cards."""
    counts = np.zeros(13, np.int64)
    suit_mask = np.zeros(4, np.int64)
    all_mask = 0
    for c in cards:
        r = c >> 2
        counts[r] += 1
        suit_mask[c & 3] |= 1 << r
        all_mask |= 1 << r
    # flushes
    for s in range(4):
        m = suit_mask[s]
        n = 0
        x = m
        while x:
            x &= x - 1
            n += 1
        if n >= 5:
            sf = _straight_high(m)
            if sf >= 0:
                return 8 << 20 | sf << 16
            return 5 << 20 | _top_bits(m, 5)
    quad = -1
    trips = -1
    trips2 = -1
    pair1 = -1
    pair2 = -1
    for r in range(12, -1, -1):
        k = counts[r]
        if k == 4:
            quad = r
        elif k == 3:
            if trips < 0:
                trips = r
            elif trips2 < 0:
                trips2 = r
        elif k == 2:
            if pair1 < 0:
                pair1 = r
            elif pair2 < 0:
                pair2 = r
    if quad >= 0:
        kick = _top_bits(all_mask & ~(1 << quad), 1) >> 16
        return 7 << 20 | quad << 16 | kick << 12
    if trips >= 0 and (trips2 >= 0 or pair1 >= 0):
        p = trips2 if trips2 > pair1 else pair1
        return 6 << 20 | trips << 16 | p << 12
    st = _straight_high(all_mask)
    if st >= 0:
        return 4 << 20 | st << 16
    if trips >= 0:
        k = _top_bits(all_mask & ~(1 << trips), 2) >> 12
        return 3 << 20 | trips << 16 | k << 8
    if pair1 >= 0 and pair2 >= 0:
        k = _top_bits(all_mask & ~(1 << pair1) & ~(1 << pair2), 1) >> 16
        return 2 << 20 | pair1 << 16 | pair2 << 12 | k << 8
    if pair1 >= 0:
        k = _top_bits(all_mask & ~(1 << pair1), 3) >> 8
        return 1 << 20 | pair1 << 16 | k << 4
    return _top_bits(all_mask, 5)


@njit(cache=True)
def eval_hand(h0: int, h1: int, board) -> int:
    buf = np.empty(2 + len(board), np.int64)
    buf[0] = h0
    buf[1] = h1
    for i in range(len(board)):
        buf[2 + i] = board[i]
    return evaluate(buf)


@njit(cache=True)
def river_strength(h0: int, h1: int, board) -> float:
    """Exact share of the pot vs a uniformly random opponent hand (5-card board)."""
    used = np.zeros(52, np.bool_)
    used[h0] = True
    used[h1] = True
    for c in board:
        used[c] = True
    me = eval_hand(h0, h1, board)
    win = 0.0
    n = 0
    for a in range(52):
        if used[a]:
            continue
        for b in range(a + 1, 52):
            if used[b]:
                continue
            opp = eval_hand(a, b, board)
            if me > opp:
                win += 1.0
            elif me == opp:
                win += 0.5
            n += 1
    return win / n


@njit(cache=True)
def _deck_without(used):
    deck = np.empty(52, np.int64)
    n = 0
    for c in range(52):
        if not used[c]:
            deck[n] = c
            n += 1
    return deck[:n]


@njit(cache=True)
def equity_vs_random(h0: int, h1: int, board, samples: int) -> float:
    """Monte Carlo all-in equity vs one random hand, any board length 0..5."""
    used = np.zeros(52, np.bool_)
    used[h0] = True
    used[h1] = True
    for c in board:
        used[c] = True
    deck = _deck_without(used)
    nb = len(board)
    need = 5 - nb
    full = np.empty(5, np.int64)
    for i in range(nb):
        full[i] = board[i]
    tot = 0.0
    for _ in range(samples):
        # partial Fisher-Yates for need + 2 cards
        for i in range(need + 2):
            j = i + np.random.randint(len(deck) - i)
            t = deck[i]
            deck[i] = deck[j]
            deck[j] = t
        for i in range(need):
            full[nb + i] = deck[i]
        me = eval_hand(h0, h1, full)
        opp = eval_hand(deck[need], deck[need + 1], full)
        if me > opp:
            tot += 1.0
        elif me == opp:
            tot += 0.5
    return tot / samples


@njit(cache=True)
def ehs2(h0: int, h1: int, board, runouts: int, opps: int) -> float:
    """Expected hand strength squared: E over runouts of (river strength)^2.

    River strength is sampled against `opps` random opponent hands. EHS^2
    rewards draws (high variance) over flat made hands, the standard
    bucketing feature from the Alberta poker group's abstraction work.
    """
    used = np.zeros(52, np.bool_)
    used[h0] = True
    used[h1] = True
    for c in board:
        used[c] = True
    deck = _deck_without(used)
    nb = len(board)
    need = 5 - nb
    full = np.empty(5, np.int64)
    for i in range(nb):
        full[i] = board[i]
    acc = 0.0
    for _ in range(runouts):
        for i in range(need):
            j = i + np.random.randint(len(deck) - i)
            t = deck[i]
            deck[i] = deck[j]
            deck[j] = t
        for i in range(need):
            full[nb + i] = deck[i]
        me = eval_hand(h0, h1, full)
        rest = len(deck) - need
        win = 0.0
        for _k in range(opps):
            a = need + np.random.randint(rest)
            b = need + np.random.randint(rest - 1)
            if b >= a:
                b += 1
            opp = eval_hand(deck[a], deck[b], full)
            if me > opp:
                win += 1.0
            elif me == opp:
                win += 0.5
        hs = win / opps
        acc += hs * hs
    return acc / runouts


# ---- preflop hand classes (169) -------------------------------------------

def hand_class(h0: int, h1: int) -> int:
    """Index 0..168 on a 13x13 grid: row = high rank (A first), col = low rank.
    Pairs on the diagonal, suited above it (row < col), offsuit below."""
    r0, r1 = h0 >> 2, h1 >> 2
    hi, lo = max(r0, r1), min(r0, r1)
    row, col = 12 - hi, 12 - lo
    if r0 == r1:
        return row * 13 + col
    if (h0 & 3) == (h1 & 3):
        return row * 13 + col          # suited: upper triangle
    return col * 13 + row              # offsuit: lower triangle


def class_name(idx: int) -> str:
    row, col = divmod(idx, 13)
    a, b = RANKS[12 - row], RANKS[12 - col]
    if row == col:
        return a + a
    if row < col:
        return a + b + "s"
    return b + a + "o"


def class_combos(idx: int) -> list[tuple[int, int]]:
    row, col = divmod(idx, 13)
    if row == col:
        r = 12 - row
        return [(r * 4 + s0, r * 4 + s1) for s0 in range(4) for s1 in range(s0 + 1, 4)]
    if row < col:
        hi, lo = 12 - row, 12 - col
        return [(hi * 4 + s, lo * 4 + s) for s in range(4)]
    hi, lo = 12 - col, 12 - row
    return [(hi * 4 + s0, lo * 4 + s1) for s0 in range(4) for s1 in range(4) if s0 != s1]
