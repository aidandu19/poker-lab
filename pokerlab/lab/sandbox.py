"""Load gated bots and play them fairly.

Three rules make results trustworthy:
1. Two tables. In duplicate, each deck is played twice with seats swapped.
   If one bot object played both, it could remember the first deal and know
   the cards the second time. So each side runs two separate instances, one
   per table, and no instance ever sees a deck twice.
2. Redacted records. After a hand, a bot learns the opponent's cards only if
   they were shown at showdown, as at a real table.
3. A time bank. Each instance gets an average of TIME_BANK_MS per decision;
   once spent it checks or folds. Exceptions also check or fold and are counted.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import math
import time
from dataclasses import dataclass, field

import numpy as np

from ..engine import BB, STANDARD, Action, Rules, play_hand
from .gate import check_file

TIME_BANK_MS = 8.0
INIT_LIMIT_S = 30.0


class GateError(Exception):
    pass


def file_sha(path) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


_MODULES: dict = {}
_FRESH = 0


def load_bot_class(path, fresh: bool = False):
    """fresh=True executes the file again as a new module, so two instances
    share no module-level state (dicts, lists, class attributes). Without it,
    a bot on table 1 could leave a note for its twin on table 2, which sees
    the same deck one hand later (found by the critic pass, 25 Dec)."""
    g = check_file(path)
    if not g.ok:
        raise GateError(g.summary())
    key = (str(path), file_sha(path))
    if fresh:
        global _FRESH
        _FRESH += 1
        spec = importlib.util.spec_from_file_location(f"arena_bot_{key[1][:12]}_{_FRESH}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.Bot
    if key not in _MODULES:
        spec = importlib.util.spec_from_file_location(f"arena_bot_{key[1][:12]}", path)
        mod = importlib.util.module_from_spec(spec)
        t = time.perf_counter()
        spec.loader.exec_module(mod)
        if time.perf_counter() - t > INIT_LIMIT_S:
            raise GateError(f"module took over {INIT_LIMIT_S}s to load")
        _MODULES[key] = mod.Bot
    return _MODULES[key]


class Guarded:
    """Wraps a submitted bot: time bank, error capture, redacted records."""

    def __init__(self, inner, label: str):
        self.inner = inner
        self.name = label
        self.spent = 0.0
        self.decisions = 0
        self.errors = 0
        self.timeouts = 0
        self.first_error = None

    def act(self, view):
        self.decisions += 1
        if self.spent > TIME_BANK_MS / 1000 * max(self.decisions, 50):
            self.timeouts += 1
            return Action("c" if view.to_call == 0 else "f")
        t = time.perf_counter()
        try:
            a = self.inner.act(view)
            if not isinstance(a, Action):
                raise TypeError(f"act returned {type(a).__name__}, not Action")
        except Exception as e:  # noqa: BLE001 - a broken bot must not stop the match
            self.errors += 1
            self.first_error = self.first_error or f"{type(e).__name__}: {e}"[:200]
            a = Action("c" if view.to_call == 0 else "f")
        self.spent += time.perf_counter() - t
        return Action(a.kind, int(a.amount) if a.amount else 0)  # drop notes: keep records small

    def hand_over(self, rec, seat):
        hook = getattr(self.inner, "hand_over", None)
        if not hook:
            return
        r = copy.copy(rec)
        if not rec.showdown:
            holes = list(rec.holes)
            holes[1 - seat] = None
            r.holes = tuple(holes)
        t = time.perf_counter()
        try:
            hook(r, seat)
        except Exception as e:  # noqa: BLE001
            self.errors += 1
            self.first_error = self.first_error or f"hand_over {type(e).__name__}: {e}"[:200]
        self.spent += time.perf_counter() - t   # hand_over counts against the time bank too

    def stats(self) -> dict:
        return {"decisions": self.decisions, "errors": self.errors, "timeouts": self.timeouts,
                "ms_per_decision": round(1000 * self.spent / max(self.decisions, 1), 3),
                "first_error": self.first_error}


def make_factory(spec):
    """spec: ('bot', path) for a submission or ('base', name) for a baseline."""
    kind, ref = spec
    if kind == "bot":
        load_bot_class(ref)  # gate check up front

        def f(table):
            inner = load_bot_class(ref, fresh=True)()  # one module per table: no shared state
            return Guarded(inner, getattr(inner, "name", "bot"))
        return f
    from .baselines import make_baseline

    def g(table):
        return make_baseline(ref, seed=table)
    return g


@dataclass
class DupResult:
    pairs: int
    pair_bb: np.ndarray = field(repr=False)
    stats_a: dict = field(default_factory=dict)
    stats_b: dict = field(default_factory=dict)

    @property
    def bb100(self):
        return float(self.pair_bb.mean() / 2 * 100)

    @property
    def se100(self):
        return float(self.pair_bb.std(ddof=1) / math.sqrt(self.pairs) / 2 * 100)


def two_table_duplicate(make_a, make_b, pairs: int, seed: int, rules: Rules = STANDARD) -> DupResult:
    a1, a2 = make_a(1), make_a(2)
    b1, b2 = make_b(3), make_b(4)
    rng = np.random.default_rng(seed)
    out = np.empty(pairs)
    for i in range(pairs):
        deck = rng.permutation(52)[:9]
        r1 = play_hand([a1, b1], deck, hand_id=2 * i, rules=rules, record_notes=False)
        r2 = play_hand([b2, a2], deck, hand_id=2 * i + 1, rules=rules, record_notes=False)
        out[i] = (r1.payoff[0] + r2.payoff[1]) / BB

    def merged(x, y):
        if not isinstance(x, Guarded):
            return {}
        s1, s2 = x.stats(), y.stats()
        d = s1["decisions"] + s2["decisions"]
        return {"decisions": d, "errors": s1["errors"] + s2["errors"],
                "timeouts": s1["timeouts"] + s2["timeouts"],
                "ms_per_decision": round((s1["ms_per_decision"] * s1["decisions"]
                                          + s2["ms_per_decision"] * s2["decisions"]) / max(d, 1), 3),
                "first_error": s1["first_error"] or s2["first_error"]}
    return DupResult(pairs, out, merged(a1, a2), merged(b1, b2))
