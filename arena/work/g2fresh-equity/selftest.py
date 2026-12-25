import sys, time
sys.path.insert(0, '/home/claude/poker-lab')
from pokerlab.lab.sandbox import make_factory, two_table_duplicate
from pokerlab.lab.variants import VARIANTS
from pokerlab.lab.gate import check_file
path = sys.argv[1]; pairs = int(sys.argv[2]); opps = sys.argv[3].split(',')
print(check_file(path).summary())
rules = VARIANTS['ante-up']
print(rules.describe())
for o in opps:
    t = time.time()
    r = two_table_duplicate(make_factory(('bot', path)), make_factory(('base', o)), pairs, 12345, rules)
    print(o, round(r.bb100, 1), '+-', round(r.se100, 1), r.stats_a, round(time.time()-t, 1))
