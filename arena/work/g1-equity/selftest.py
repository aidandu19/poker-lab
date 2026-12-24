import sys, time
sys.path.insert(0, '/home/claude/poker-lab')
from pokerlab.lab.gate import check_file
from pokerlab.lab.sandbox import make_factory, two_table_duplicate
from pokerlab.lab.variants import ANTE_UP
path = sys.argv[1]; pairs = int(sys.argv[2]) if len(sys.argv) > 2 else 100
opps = sys.argv[3].split(',') if len(sys.argv) > 3 else ['station', 'nit']
print(check_file(path).summary())
fa = make_factory(('bot', path))
for o in opps:
    t = time.time()
    r = two_table_duplicate(fa, make_factory(('base', o)), pairs, 7, ANTE_UP)
    print(o, round(r.bb100, 1), '+-', round(r.se100, 1), r.stats_a, round(time.time() - t, 1), 's')
