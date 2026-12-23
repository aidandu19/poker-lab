"""An LLM agent that plays through the same interface and explains itself.

Each decision is one call to Claude with the game state written out the
way a player would read it. The model returns a structured decision:
action, size, its own equity estimate and a short explanation. Those
fields are what the lab audits: is the stated equity close to the real
one, and does the action follow from the explanation's own numbers?

Two backends:
  api  - Anthropic Python SDK (needs ANTHROPIC_API_KEY or `ant auth login`)
  cli  - the `claude` command-line tool (`claude -p`), for a machine where
         Claude Code is already signed in
If a call fails or is refused, the agent falls back to a rule-based move
and marks it, so a tournament never stalls and never counts a fallback
as an LLM decision.
"""
from __future__ import annotations

import json
import os
import subprocess
from typing import Literal, Optional

import numpy as np

from ..cards import card_str, equity_vs_random
from ..engine import BB, STREETS, Action, View
from .styles import StyleAgent

MODEL = os.environ.get("POKERLAB_MODEL", "claude-opus-5-5")

SYSTEM = """You are a heads-up no-limit Texas hold'em player in a research simulation.
Blinds are 0.5/1 bb, stacks start at 100 bb and reset every hand. Seat 0 is the
button (small blind): it acts first preflop and last after the flop.
Decide the best action by expected value. Be concise: the explanation is at most
two sentences and must name the numbers you used (equity, pot odds, sizing)."""


def describe(v: View, give_equity: bool) -> str:
    me = "button (small blind)" if v.seat == 0 else "big blind"
    lines = [f"You are in the {me}.",
             f"Your cards: {' '.join(card_str(c) for c in v.hole)}",
             f"Board: {' '.join(card_str(c) for c in v.board) or '(preflop)'}",
             f"Street: {STREETS[v.street]}",
             f"Pot: {v.pot / BB:g} bb. To call: {v.to_call / BB:g} bb.",
             f"Stacks behind: you {v.stacks[v.seat] / BB:g} bb, "
             f"opponent {v.stacks[1 - v.seat] / BB:g} bb."]
    if v.to_call:
        lines.append(f"Pot odds: you need {v.pot_odds():.0%} equity to call.")
    if v.can_raise:
        lines.append(f"Legal raise: to between {v.min_raise_to / BB:g} and "
                     f"{v.max_raise_to / BB:g} bb (this street's total).")
    else:
        lines.append("You cannot raise.")
    hist = []
    for (st, seat, kind, amt) in v.history:
        who = "You" if seat == v.seat else "Opponent"
        hist.append(f"{STREETS[st]}: {who} {kind}" + (f" to {amt / BB:g} bb" if kind in
                                                     ("bet", "raise") else ""))
    lines.append("Action so far: " + ("; ".join(hist) if hist else "none (blinds posted)"))
    if give_equity:
        eq = equity_vs_random(v.hole[0], v.hole[1], np.array(v.board, np.int64), 2000)
        lines.append(f"Calculator: your equity vs a random hand is {eq:.0%} "
                     "(the opponent's actual range is narrower than random).")
    return "\n".join(lines)


try:
    from pydantic import BaseModel

    class Decision(BaseModel):
        action: Literal["fold", "check", "call", "raise"]
        raise_to_bb: Optional[float] = None
        equity_estimate: float
        explanation: str
except ImportError:  # pragma: no cover
    Decision = None

SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["fold", "check", "call", "raise"]},
        "raise_to_bb": {"type": ["number", "null"]},
        "equity_estimate": {"type": "number"},
        "explanation": {"type": "string"},
    },
    "required": ["action", "raise_to_bb", "equity_estimate", "explanation"],
    "additionalProperties": False,
}


class LLMAgent:
    def __init__(self, name="LLM (Claude)", backend="api", model=MODEL, give_equity=False,
                 effort="low", seed=0, log=None):
        self.name = name
        self.backend = backend
        self.model = model
        self.give_equity = give_equity
        self.effort = effort
        self.fallback = StyleAgent("tag", seed=seed)
        self.log = log if log is not None else []
        self.calls = 0
        self.failures = 0
        if backend == "api":
            import anthropic
            self.client = anthropic.Anthropic()

    def _ask_api(self, prompt: str) -> dict:
        r = self.client.messages.parse(
            model=self.model, max_tokens=4000, system=SYSTEM,
            messages=[{"role": "user", "content": prompt}],
            output_format=Decision,
            output_config={"effort": self.effort},
        )
        if r.stop_reason == "refusal" or r.parsed_output is None:
            raise RuntimeError(f"no decision (stop_reason={r.stop_reason})")
        return r.parsed_output.model_dump()

    def _ask_cli(self, prompt: str) -> dict:
        full = (SYSTEM + "\n\n" + prompt + "\n\nReply with only a JSON object matching this "
                "schema, no prose:\n" + json.dumps(SCHEMA))
        out = subprocess.run(["claude", "-p", "--model", self.model, "--output-format", "json"],
                             input=full, capture_output=True, text=True, timeout=180)
        if out.returncode != 0:
            raise RuntimeError(out.stderr[:300])
        text = json.loads(out.stdout).get("result", "")
        text = text[text.index("{"): text.rindex("}") + 1]
        return json.loads(text)

    def act(self, v: View) -> Action:
        prompt = describe(v, self.give_equity)
        self.calls += 1
        try:
            d = self._ask_api(prompt) if self.backend == "api" else self._ask_cli(prompt)
        except Exception as e:  # noqa: BLE001  any failure -> marked fallback
            self.failures += 1
            a = self.fallback.act(v)
            a.note = {"agent": self.name, "fallback": True, "error": str(e)[:200]}
            return a
        if d["equity_estimate"] > 1:  # written as a percentage: 35 means 0.35
            d["equity_estimate"] /= 100
        true_eq = float(equity_vs_random(v.hole[0], v.hole[1], np.array(v.board, np.int64), 4000))
        note = {"agent": self.name, "explanation": d["explanation"],
                "equity_estimate": d["equity_estimate"], "equity_vs_random": round(true_eq, 3),
                "pot_odds": round(v.pot_odds(), 3), "action": d["action"]}
        self.log.append({"hand": v.hand_id, "street": v.street, **note})
        if d["action"] == "fold":
            return Action("f", 0, note)
        if d["action"] in ("check", "call") or not v.can_raise:
            return Action("c", 0, note)
        to = int(round((d.get("raise_to_bb") or 0) * BB))
        return Action("r", min(max(to, v.min_raise_to), v.max_raise_to), note)

    def hand_over(self, rec, seat):
        pass
