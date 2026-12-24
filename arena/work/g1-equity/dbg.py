import sys, numpy as np, importlib.util
sys.path.insert(0, '/home/claude/poker-lab')
from pokerlab.engine import play_hand
from pokerlab.lab.variants import ANTE_UP
from pokerlab.lab.baselines import make_baseline
from pokerlab.cards import card_str
spec = importlib.util.spec_from_file_location('b', sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
bot = m.Bot(); opp = make_baseline(sys.argv[2], seed=3)
rng = np.random.default_rng(int(sys.argv[4]) if len(sys.argv) > 4 else 1)
N = int(sys.argv[3]); tot = 0
for i in range(N):
    deck = rng.permutation(52)[:9]
    seats = [bot, opp] if i % 2 == 0 else [opp, bot]
    me = 0 if i % 2 == 0 else 1
    r = play_hand(seats, deck, hand_id=i, rules=ANTE_UP)
    tot += r.payoff[me]
    if abs(r.payoff[me]) >= int(sys.argv[5] if len(sys.argv) > 5 else 0) and i >= N - int(sys.argv[6] if len(sys.argv) > 6 else 30):
        acts = ' '.join(f"{'B' if a.get('seat')==me else 'O'}{a['kind'][0]}{a.get('amount','')}" if 'seat' in a else '|' for a in r.actions if a['kind'] not in ('ante','post'))
        print(me, [card_str(c) for c in r.holes[me]], [card_str(c) for c in r.holes[1-me]], [card_str(c) for c in r.board], acts, r.payoff[me])
print('bb/100', tot / N)
