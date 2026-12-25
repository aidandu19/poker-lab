import sys, collections
sys.path.insert(0, '/home/claude/poker-lab')
from pokerlab.lab.sandbox import two_table_duplicate, make_factory, load_bot_class
from pokerlab.lab.variants import ANTE_UP
A = load_bot_class(sys.argv[1]); B = load_bot_class(sys.argv[2])
opp = sys.argv[3]; n = int(sys.argv[4])
diff = collections.Counter(); tot = collections.Counter()
class Sh:
    name = 'sh'
    def __init__(self): self.a = A(); self.b = B()
    def act(self, v):
        x = self.a.act(v); y = self.b.act(v)
        key = (v.street, v.seat, 'face' if v.to_call else 'open', len([h for h in v.history if h[2] in ('bet','raise')]))
        tot[key] += 1
        if x.kind != y.kind or (x.kind == 'r' and abs(x.amount - y.amount) > 30):
            diff[(key, x.kind + str(x.amount if x.kind=='r' else ''), y.kind + str(y.amount if y.kind=='r' else ''))] += 1
        return x
    def hand_over(self, r, s): self.a.hand_over(r, s); self.b.hand_over(r, s)
r = two_table_duplicate(lambda t: Sh(), make_factory(('base', opp)), n, 4242, ANTE_UP)
print(opp, round(r.bb100, 1), '+-', round(r.se100, 1))
for k, c in diff.most_common(25): print(c, k)
print(sorted(tot.items())[:30])
