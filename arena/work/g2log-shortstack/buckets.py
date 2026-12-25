import sys, collections
sys.path.insert(0, '/home/claude/poker-lab')
from pokerlab.lab.sandbox import two_table_duplicate, make_factory, load_bot_class
from pokerlab.lab.variants import ANTE_UP
A = load_bot_class(sys.argv[1])
s = collections.defaultdict(lambda: [0, 0.0])
class B(A):
    def hand_over(self, rec, seat):
        acts = [a for a in rec.actions if 'seat' in a and a['kind'] in ('fold','check','call','bet','raise')]
        pre = ''.join(('M' if a['seat']==seat else 'o') + a['kind'][0] for a in acts if a['street']==0)
        last = acts[-1] if acts else None
        end = 'sd' if rec.showdown else ('weF' if last and last['seat']==seat else 'opF')
        k = (seat, pre[:10], len(rec.board) if not rec.showdown else 5, end)
        s[k][0] += 1; s[k][1] += rec.payoff[seat] / 100
        super().hand_over(rec, seat)
r = two_table_duplicate(lambda t: B(), make_factory(('base', sys.argv[2])), int(sys.argv[3]), 31337, ANTE_UP)
print(sys.argv[2], round(r.bb100, 1), '+-', round(r.se100, 1))
for k, v in sorted(s.items(), key=lambda kv: kv[1][1]):
    if abs(v[1]) > 8: print(k, v[0], round(v[1], 1))
