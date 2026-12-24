"""Heads-up no-limit hold'em engine.

Seat 0 posts the small blind and is the button: it acts first preflop and
last on every later street. Amounts are chips; the big blind is 100 chips,
so 100 chips = 1 bb. Stacks reset every hand (cash-game style), which keeps
results comparable hand to hand and lets matches be played in duplicate.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Protocol

import numpy as np

from .cards import card_str, eval_hand

SB, BB = 50, 100
STREETS = ["preflop", "flop", "turn", "river"]


@dataclass(frozen=True)
class Rules:
    """Game variant. The default is the standard game every earlier result used.

    ante: chips each player puts in as dead money before the blinds (it does
    not count towards calling the big blind). pot_limit: a raise can be at
    most the size of the pot after calling, instead of any amount up to all in.
    """
    name: str = "standard"
    stack_bb: int = 100
    ante: int = 0
    pot_limit: bool = False

    def describe(self) -> str:
        bits = [f"{self.stack_bb}bb stacks", "pot-limit" if self.pot_limit else "no-limit"]
        if self.ante:
            bits.append(f"{self.ante / BB:g}bb ante each")
        return f"{self.name}: heads-up hold'em, " + ", ".join(bits)


STANDARD = Rules()


@dataclass
class Action:
    kind: str                  # 'f' fold, 'c' check/call, 'r' raise/bet to `amount`
    amount: int = 0            # total chips committed this street after a raise
    note: Optional[dict] = None  # optional explanation the agent attaches

    def __repr__(self):
        return {"f": "fold", "c": "call"}.get(self.kind, f"raise to {self.amount}")


@dataclass
class View:
    """Everything one player is allowed to see when acting."""
    seat: int
    hole: tuple
    board: tuple
    street: int
    pot: int                   # chips in the middle, including this street's bets
    to_call: int
    committed: tuple           # this street, per seat
    stacks: tuple              # behind, per seat
    min_raise_to: int          # 0 when a raise is not possible
    max_raise_to: int
    history: list              # [(street, seat, kind, amount)]
    hand_id: int = 0
    rules: Rules = STANDARD

    @property
    def can_raise(self) -> bool:
        return self.min_raise_to > 0

    @property
    def in_position(self) -> bool:
        return self.seat == 0

    def pot_odds(self) -> float:
        return self.to_call / (self.pot + self.to_call) if self.to_call else 0.0


class Agent(Protocol):
    name: str

    def act(self, view: View) -> Action: ...
    def hand_over(self, record: "HandRecord", seat: int) -> None: ...


@dataclass
class HandRecord:
    hand_id: int
    players: tuple
    holes: tuple
    board: tuple
    actions: list = field(default_factory=list)   # dicts for replay
    payoff: tuple = (0, 0)                        # chips won per seat
    showdown: bool = False
    winner: int = -1
    hand_names: tuple = ("", "")

    def to_json(self) -> dict:
        return {
            "id": self.hand_id,
            "players": list(self.players),
            "holes": [[card_str(c) for c in h] for h in self.holes],
            "board": [card_str(c) for c in self.board],
            "actions": self.actions,
            "payoff": list(self.payoff),
            "showdown": self.showdown,
            "winner": self.winner,
            "hand_names": list(self.hand_names),
        }


def _hand_name(score: int) -> str:
    from .cards import CATEGORY_NAMES
    return CATEGORY_NAMES[score >> 20]


def play_hand(agents, deck, stack: int | None = None, hand_id: int = 0,
              record_notes: bool = True, rules: Rules = STANDARD) -> HandRecord:
    """Play one hand. agents[0] is the small blind / button.

    deck: sequence of at least 9 card ints. Cards 0-1 go to seat 0, 2-3 to
    seat 1, 4-8 are the board. Using the same deck with seats swapped is
    how duplicate matches cancel out card luck.
    """
    holes = ((int(deck[0]), int(deck[1])), (int(deck[2]), int(deck[3])))
    full_board = tuple(int(c) for c in deck[4:9])
    if stack is None:
        stack = rules.stack_bb * BB
    ante = rules.ante
    stacks = [stack - SB - ante, stack - BB - ante]
    total = [SB + ante, BB + ante]
    street_c = [SB, BB]
    history: list = []
    rec = HandRecord(hand_id, tuple(a.name for a in agents), holes, ())
    if ante:
        rec.actions.append({"street": 0, "kind": "ante", "amount": ante, "pot": 2 * ante})
    rec.actions.append({"street": 0, "seat": 0, "kind": "post", "amount": SB, "pot": SB + 2 * ante})
    rec.actions.append({"street": 0, "seat": 1, "kind": "post", "amount": BB,
                        "pot": SB + BB + 2 * ante})
    folded = -1
    street = 0
    last_raise = BB
    for street in range(4):
        board = full_board[:[0, 3, 4, 5][street]]
        if street > 0:
            street_c = [0, 0]
            last_raise = BB
            rec.actions.append({"street": street, "kind": "deal",
                                "board": [card_str(c) for c in board],
                                "pot": total[0] + total[1]})
        if min(stacks) == 0:
            continue  # someone is all-in: just run the board out
        to_act = 0 if street == 0 else 1
        acted = [False, False]
        while True:
            other = 1 - to_act
            to_call = street_c[other] - street_c[to_act]
            if acted[to_act] and to_call == 0:
                break
            if stacks[to_act] == 0:
                break
            max_to = street_c[to_act] + stacks[to_act]
            # can't raise if opponent is all-in or we can't exceed the call
            can_raise = stacks[other] > 0 and max_to > street_c[other]
            if can_raise:
                min_to = min(street_c[other] + last_raise, max_to)
                # never let a raise exceed what the opponent can match
                max_to = min(max_to, street_c[other] + stacks[other])
                if rules.pot_limit:
                    # pot-limit: call, then raise by at most the pot after the call
                    pot_after_call = total[0] + total[1] + (street_c[other] - street_c[to_act])
                    max_to = min(max_to, street_c[other] + pot_after_call)
                min_to = min(min_to, max_to)
            else:
                min_to = 0
            view = View(seat=to_act, hole=holes[to_act], board=board, street=street,
                        pot=total[0] + total[1], to_call=min(to_call, stacks[to_act]),
                        committed=tuple(street_c), stacks=tuple(stacks),
                        min_raise_to=min_to, max_raise_to=max_to if can_raise else 0,
                        history=list(history), hand_id=hand_id, rules=rules)
            act = agents[to_act].act(view)
            kind = act.kind
            if kind == "f" and to_call == 0:
                kind = "c"  # never fold when checking is free
            if kind == "r" and not can_raise:
                kind = "c"
            entry = {"street": street, "seat": to_act}
            if kind == "f":
                folded = to_act
                entry.update(kind="fold", amount=0)
            elif kind == "c":
                pay = min(to_call, stacks[to_act])
                stacks[to_act] -= pay
                street_c[to_act] += pay
                total[to_act] += pay
                entry.update(kind="call" if pay else "check", amount=pay)
            else:
                amt = int(max(min_to, min(act.amount, max_to)))
                pay = amt - street_c[to_act]
                raise_size = amt - street_c[other]
                if raise_size >= last_raise:
                    last_raise = raise_size
                stacks[to_act] -= pay
                street_c[to_act] = amt
                total[to_act] += pay
                entry.update(kind="raise" if street_c[other] > 0 else "bet", amount=amt,
                             allin=stacks[to_act] == 0)
                acted = [False, False]
            acted[to_act] = True
            entry["pot"] = total[0] + total[1]
            entry["stacks"] = list(stacks)
            if record_notes and act.note:
                entry["note"] = act.note
            rec.actions.append(entry)
            history.append((street, to_act, entry["kind"], entry["amount"]))
            if folded >= 0:
                break
            to_act = other
        if folded >= 0:
            break
    pot = total[0] + total[1]
    if folded >= 0:
        win = 1 - folded
        rec.board = full_board[:[0, 3, 4, 5][street]]
        rec.winner = win
        pay = [0, 0]
        pay[win] = pot - total[win]
        pay[folded] = -total[folded]
        rec.payoff = tuple(pay)
    else:
        rec.board = full_board
        b = np.array(full_board, dtype=np.int64)
        s0 = eval_hand(holes[0][0], holes[0][1], b)
        s1 = eval_hand(holes[1][0], holes[1][1], b)
        rec.showdown = True
        rec.hand_names = (_hand_name(s0), _hand_name(s1))
        if s0 == s1:
            rec.winner = -1
            rec.payoff = (pot // 2 - total[0], pot - pot // 2 - total[1])
        else:
            win = 0 if s0 > s1 else 1
            rec.winner = win
            pay = [0, 0]
            pay[win] = pot - total[win]
            pay[1 - win] = -total[1 - win]
            rec.payoff = tuple(pay)
    for seat, a in enumerate(agents):
        hook = getattr(a, "hand_over", None)
        if hook:
            hook(rec, seat)
    return rec
