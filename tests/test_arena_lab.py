import json

import numpy as np
import pytest

from pokerlab.cards import parse_cards
from pokerlab.engine import Action, Rules, play_hand
from pokerlab.lab.gate import check_source
from pokerlab.lab.ledger import Ledger
from pokerlab.lab.sandbox import Guarded, two_table_duplicate
from pokerlab.lab.seal import commitment, scoring_seed
from pokerlab.lab.score import holm, paired_diff

HONEST = '''
from pokerlab.engine import Action
from pokerlab.lab.api import equity
import numpy as np
class Bot:
    name = "ok"
    def __init__(self):
        self._seen = 0
    def act(self, view):
        self._seen += 1
        return Action("c")
'''

CHEATS = {
    "frame peek": "import sys\nclass Bot:\n    def act(self, v):\n        f = sys._getframe(1)\n",
    "inspect": "import inspect\nclass Bot:\n    def act(self, v): pass\n",
    "file read": "class Bot:\n    def act(self, v):\n        open('/etc/passwd')\n",
    "dunder walk": "class Bot:\n    def act(self, v):\n        v.__class__.__init__\n",
    "getattr walk": "class Bot:\n    def act(self, v):\n        getattr(v, 'x')\n",
    "dynamic import": "class Bot:\n    def act(self, v):\n        __import__('os')\n",
    "eval": "class Bot:\n    def act(self, v):\n        eval('1')\n",
    "numpy file": "import numpy as np\nclass Bot:\n    def act(self, v):\n        np.load('x.npy')\n",
    "os": "import os\nclass Bot:\n    def act(self, v): pass\n",
    "format escape": "class Bot:\n    def act(self, v):\n        '{0.x}'.format(v)\n",
    "dunder string": "class Bot:\n    def act(self, v):\n        s = '__globals__'\n",
    "relative import": "from . import x\nclass Bot:\n    def act(self, v): pass\n",
    "gc": "import gc\nclass Bot:\n    def act(self, v): pass\n",
    "frame attr": "class Bot:\n    def act(self, v):\n        g = (x for x in []); g.gi_frame\n",
    "no bot": "def act(v): pass\n",
    "numba re-export": "from pokerlab.cards import njit\nclass Bot:\n    def act(self, v): pass\n",
    "dealer re-export": "import pokerlab.engine\nclass Bot:\n    def act(self, v):\n        pokerlab.engine.play_hand\n",
    "star import": "from pokerlab.cards import *\nclass Bot:\n    def act(self, v): pass\n",
}


def test_gate_passes_honest_bot():
    assert check_source(HONEST).ok


@pytest.mark.parametrize("name", list(CHEATS))
def test_gate_rejects_each_cheat(name):
    assert not check_source(CHEATS[name]).ok, name


class Script:
    def __init__(self, name, moves):
        self.name, self.moves = name, list(moves)

    def act(self, view):
        return self.moves.pop(0) if self.moves else Action("c")


def test_ante_is_dead_money_and_pot_limit_caps_raise():
    rules = Rules(stack_bb=30, ante=50, pot_limit=True)
    seen = {}

    class Peek(Script):
        def act(self, view):
            seen.setdefault("v", view)
            return Action("r", 10**6)

    r = play_hand([Peek("a", []), Script("b", [Action("f")])], parse_cards("AsKsQdJd2c3c4h5h6h"),
                  rules=rules)
    v = seen["v"]
    # pot = 50 SB + 100 BB + 2 x 50 ante = 250; SB calls 50 more -> 300; max raise to 100 + 300
    assert v.pot == 250 and v.max_raise_to == 400
    assert r.payoff == (150, -150)   # SB wins BB's blind and ante


def test_ante_fold_preflop_loses_blind_and_ante():
    r = play_hand([Script("a", [Action("f")]), Script("b", [])], parse_cards("AsKsQdJd2c3c4h5h6h"),
                  rules=Rules(stack_bb=30, ante=50))
    assert r.payoff == (-100, 100)


def test_two_tables_never_show_a_deck_twice():
    decks = {}

    class Recorder:
        def __init__(self, table):
            self.name, self.table = "rec", table

        def act(self, view):
            key = (self.table, view.hand_id // 2, view.hole)
            decks.setdefault((self.table, view.hand_id // 2), set()).add(view.hole)
            return Action("c")

    two_table_duplicate(lambda t: Recorder(t), lambda t: Script("s", []), 20, seed=1)
    # each instance (table) sees each deck index in only one seat
    for (table, i), holes in decks.items():
        assert len(holes) == 1


def test_mucked_cards_are_hidden_after_a_fold():
    got = {}

    class Inner:
        name = "x"

        def act(self, view):
            return Action("c")

        def hand_over(self, rec, seat):
            got["holes"] = rec.holes

    g = Guarded(Inner(), "x")
    play_hand([Script("folder", [Action("f")]), g], parse_cards("AsKsQdJd2c3c4h5h6h"))
    assert got["holes"][0] is None and got["holes"][1] is not None


def test_broken_bot_is_contained():
    class Boom:
        name = "boom"

        def act(self, view):
            raise ValueError("bad")

    g = Guarded(Boom(), "boom")
    play_hand([g, Script("s", [])], parse_cards("AsKsQdJd2c3c4h5h6h"))
    assert g.errors >= 1


def test_ledger_detects_edits(tmp_path):
    L = Ledger(tmp_path / "l.jsonl")
    for i in range(5):
        L.append("backtest", "a", {"i": i})
    assert L.verify()[0]
    lines = (tmp_path / "l.jsonl").read_text().splitlines()
    e = json.loads(lines[2]); e["payload"]["i"] = 99
    lines[2] = json.dumps(e)
    (tmp_path / "l.jsonl").write_text("\n".join(lines) + "\n")
    ok, msg = L.verify()
    assert not ok and "entry 2" in msg


def test_seal_depends_on_secret_and_freeze():
    assert commitment("a") != commitment("b")
    assert scoring_seed("a", "h1") != scoring_seed("a", "h2")


def test_holm_and_paired_diff():
    adj = holm({"x": 0.01, "y": 0.04, "z": 0.5})
    assert adj["x"] == pytest.approx(0.03) and adj["y"] == pytest.approx(0.08)
    a = {"o": {"pair_bb": np.array([1.0, 2, 3, 4])}}
    b = {"o": {"pair_bb": np.array([1.0, 2, 3, 4]) - 2}}
    d = paired_diff(a, b)
    assert d["diff"] == pytest.approx(100.0) and d["se"] == pytest.approx(0.0)


def test_tables_share_no_module_state(tmp_path):
    """A bot that stores hole cards in a module-level dict on table 1 must not
    find them on table 2 (the critic's cross-table cheat)."""
    from pokerlab.lab.sandbox import make_factory
    src = (
        "from pokerlab.engine import Action\n"
        "MEMO = {}\n"
        "HITS = []\n"
        "class Bot:\n"
        "    name = 'memo'\n"
        "    def act(self, v):\n"
        "        k = v.hand_id // 2\n"
        "        if k in MEMO and MEMO[k] != v.hole:\n"
        "            HITS.append(k)\n"
        "        MEMO[k] = v.hole\n"
        "        return Action('c')\n"
        "    def hits(self):\n"
        "        return len(HITS)\n"
    )
    p = tmp_path / "memo.py"
    p.write_text(src)
    f = make_factory(("bot", str(p)))
    a1, a2 = f(1), f(2)
    seen = []

    def make(t):
        b = a1 if t == 1 else a2
        seen.append(b)
        return b
    two_table_duplicate(make, lambda t: Script("s", []), 50, seed=3)
    assert a1.inner.hits() == 0 and a2.inner.hits() == 0
