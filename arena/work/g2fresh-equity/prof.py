import sys, cProfile, pstats
sys.path.insert(0, '/home/claude/poker-lab')
from pokerlab.lab.sandbox import make_factory, two_table_duplicate
from pokerlab.lab.variants import VARIANTS
cProfile.run("two_table_duplicate(make_factory(('bot', sys.argv[1])), make_factory(('base', 'station')), 60, 1, VARIANTS['ante-up'])", '/tmp/g2fe.prof')
pstats.Stats('/tmp/g2fe.prof').sort_stats('tottime').print_stats(12)
