import sys, collections
sys.path.insert(0, '/home/claude/poker-lab')
from pokerlab.lab.sandbox import two_table_duplicate, make_factory, load_bot_class
from pokerlab.lab.variants import ANTE_UP
A = load_bot_class('bot_v4.py')
cnt = collections.Counter()
class B(A):
    def learn_thresholds(self, combo):
        for e in self.pev: cnt[(self.seat, e[1], e[0] in self.cache)] += 1
        cnt[(self.seat,'sd')] += 1
        super().learn_thresholds(combo)
r = two_table_duplicate(lambda t: B(), make_factory(('base', 'tag')), 100, 777, ANTE_UP)
print(cnt)
