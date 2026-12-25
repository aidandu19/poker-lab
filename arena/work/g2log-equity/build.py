"""Merge eq7 (renamed with Q_ prefix) and an mc bot (renamed Bot->MCBot) into one file with a router."""
import io, sys, tokenize
eq_path, mc_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
EQN = {"EQT","COMBOS","NC","CA","CB","CAL","CBL","PCT","CARD_MASK","EQA","e_top","cum","e_band","re_",
       "size_bucket","BUCKET_FRAC","Bot","_i","_a","_b"}
def rename(src, names, pre):
    toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    res = []; prev = None
    for t in toks:
        if t.type == tokenize.NAME and t.string in names and not (prev and prev.string == "."):
            t = t._replace(string=pre + t.string)
        res.append(t); prev = t if t.type not in (tokenize.NL, tokenize.COMMENT) else prev
    return tokenize.untokenize(res)
eq = open(eq_path).read(); mc = open(mc_path).read()
def strip_header(s):
    lines = s.split("\n"); body = []; imports = []
    for l in lines:
        if l.startswith("import ") or l.startswith("from "):
            imports.append(l)
        else:
            body.append(l)
    return imports, "\n".join(body)
ie, eqb = strip_header(eq); im, mcb = strip_header(mc)
eqb = rename(eqb, EQN, "Q_")
mcb = rename(mcb, {"Bot"}, "MC")
imports = []
for l in ie + im:
    if l not in imports: imports.append(l)
ROUTER = '''

class Bot:
    """Router: both sub-models learn from every hand; the range model (Q_Bot) acts unless the
    noise-share estimate u says the opponent's actions do not track its cards (then MCBot acts)."""
    name = "g2log-equity"
    UTHR = 0.9

    def __init__(self):
        self.q = Q_Bot()
        self.m = MCBot()
        self.hid = None
        self.cur = self.q

    def act(self, view):
        if view.hand_id != self.hid:
            self.hid = view.hand_id
            self.cur = self.m if self.m.u >= self.UTHR else self.q
            if self.m.rules is None:
                self.m.rules = view.rules
        return self.cur.act(view)

    def hand_over(self, record, seat):
        self.q.hand_over(record, seat)
        self.m.hand_over(record, seat)


def _warm_up():
    # compile/load the numba evaluators at import time so the first decisions stay fast
    eval_hand(0, 5, np.array([10, 20, 30], dtype=np.int64))
    hand_class(0, 5)
    Q_Bot.board_scores([10, 20, 30, 40, 44])
    m = MCBot()
    m.new_hand(-1, (0, 5), 0, None)
    for st, bd in ((1, (10, 20, 30)), (2, (10, 20, 30, 40)), (3, (10, 20, 30, 40, 44))):
        m.street_data(st, bd)


_warm_up()
'''
src = '"""g2log-equity: equity-vs-range EV bot (g1-equity range model) with a noise-aware fallback (g1-montecarlo model) for opponents whose actions do not track their cards."""\n' + "\n".join(imports) + "\n" + eqb + "\n" + mcb + ROUTER
open(out, "w").write(src)
print(len(src))
