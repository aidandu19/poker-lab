import sys
sys.path.insert(0, '/home/claude/poker-lab')
from pokerlab.lab.sandbox import two_table_duplicate, make_factory, load_bot_class
from pokerlab.lab.variants import ANTE_UP
A = load_bot_class(sys.argv[1]); n = int(sys.argv[2])
for opp in sys.argv[3:]:
    bots = []
    def mk(t):
        b = A(); bots.append(b); return b
    r = two_table_duplicate(mk, make_factory(('base', opp)), n, 777, ANTE_UP)
    print(opp, round(r.bb100), [(round(b.TV, 3), round(b.TR, 3), round(b.u, 2)) for b in bots])
