import sys, time
sys.path.insert(0, '/home/claude/poker-lab')
from pokerlab.lab.sandbox import two_table_duplicate, make_factory
from pokerlab.lab.variants import ANTE_UP
opp = sys.argv[2]; n = int(sys.argv[3]); seed = int(sys.argv[4]) if len(sys.argv) > 4 else 999
t = time.time()
r = two_table_duplicate(make_factory(('bot', sys.argv[1])), make_factory(('base', opp)), n, seed, ANTE_UP)
print(opp, round(r.bb100, 1), '+-', round(r.se100, 1), r.stats_a, round(time.time() - t, 1))
