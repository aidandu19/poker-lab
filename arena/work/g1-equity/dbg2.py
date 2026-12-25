import sys, numpy as np, importlib.util
sys.path.insert(0, '/home/claude/poker-lab')
from pokerlab.engine import play_hand
from pokerlab.lab.variants import ANTE_UP
from pokerlab.lab.baselines import make_baseline
from pokerlab.cards import card_str
spec = importlib.util.spec_from_file_location('b', sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
bot = m.Bot(); opp = make_baseline(sys.argv[2], seed=3)
class W:
    name='w'
    def act(s, v):
        a = bot.act(v)
        if LOG: print('  st', v.street, 'pot', v.pot, 'tc', v.to_call, [card_str(c) for c in v.hole], [card_str(c) for c in v.board], 'band', tuple(round(x,3) for x in bot.band), [(round(e,1), repr(x)) for e,x in bot.dbg[:4]])
        return a
    def hand_over(s, r, seat): bot.hand_over(r, seat)
w = W(); rng = np.random.default_rng(5); N = int(sys.argv[3]); LOG=False
for i in range(N):
    LOG = i >= N - int(sys.argv[4])
    deck = rng.permutation(52)[:9]
    seats = [w, opp] if i % 2 == 0 else [opp, w]
    me = i % 2
    r = play_hand(seats, deck, hand_id=i, rules=ANTE_UP)
    if LOG: print(me, [card_str(c) for c in r.holes[1-me]], r.payoff[me])
print("alphas", bot.a_pre, bot.a_post, bot.sd_pre, bot.sd_riv)
for k, val in sorted(bot.st.items(), key=str): print(k, {a: int(b) for a, b in val.items()})
