import sys, collections
sys.path.insert(0, '/home/claude/poker-lab')
from pokerlab.lab.sandbox import two_table_duplicate, make_factory, load_bot_class
from pokerlab.lab.variants import ANTE_UP
A = load_bot_class('bot_v4.py')
cnt = collections.Counter()
class B(A):
    def hand_over(self, rec, seat):
        cnt[(seat, rec.showdown, rec.holes[1-seat] is not None, len(rec.board))] += 1
        super().hand_over(rec, seat)
r = two_table_duplicate(lambda t: B(), make_factory(('base', sys.argv[1])), 100, 777, ANTE_UP)
print(sorted(cnt.items()))
