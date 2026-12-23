"""The LLM agent's plumbing, with Claude replaced by a stub."""
from pokerlab.agents.llm_agent import LLMAgent, describe
from pokerlab.agents.styles import StyleAgent
from pokerlab.arena import duplicate_match


class Stub(LLMAgent):
    def __init__(self, **kw):
        super().__init__(backend="cli", **kw)

    def _ask_cli(self, prompt):
        assert "Your cards:" in prompt and "Pot:" in prompt
        to_call = "To call: 0 bb" not in prompt
        if to_call:
            return {"action": "call", "raise_to_bb": None, "equity_estimate": 0.5,
                    "explanation": "Getting a decent price with a medium hand."}
        return {"action": "raise", "raise_to_bb": 3, "equity_estimate": 0.55,
                "explanation": "Taking the initiative."}


def test_llm_agent_plays_full_matches_and_logs():
    log = []
    r = duplicate_match(lambda: Stub(log=log), lambda: StyleAgent("tag", seed=1), pairs=20,
                        seed=2, keep_samples=4)
    assert len(log) > 20 and all("equity_vs_random" in d for d in log)
    notes = [a.get("note") for h in r.samples for a in h["actions"] if a.get("note")]
    assert any(n.get("explanation") for n in notes)


def test_failure_falls_back_and_is_marked():
    class Broken(Stub):
        def _ask_cli(self, prompt):
            raise TimeoutError("no answer")

    a = Broken()
    duplicate_match(lambda: a, lambda: StyleAgent("nit", seed=1), pairs=5, seed=3)
    assert a.failures == a.calls > 0


def test_equity_written_as_a_percentage_is_read_as_one():
    class Percent(Stub):
        def _ask_cli(self, prompt):
            return {**super()._ask_cli(prompt), "equity_estimate": 35}
        _ask_api = _ask_cli

    log = []
    duplicate_match(lambda: Percent(log=log), lambda: StyleAgent("tag", seed=1), 2, seed=3)
    assert log and all(d["equity_estimate"] == 0.35 for d in log)
