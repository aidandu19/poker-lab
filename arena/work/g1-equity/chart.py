import sys, numpy as np, importlib.util
sys.path.insert(0, '/home/claude/poker-lab')
from pokerlab.engine import View, Action, play_hand
from pokerlab.lab.variants import ANTE_UP
from pokerlab.lab.baselines import make_baseline
from pokerlab.cards import class_combos, class_name
spec = importlib.util.spec_from_file_location('b', sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
bot = m.Bot()
if len(sys.argv) > 2:
    opp = make_baseline(sys.argv[2], seed=3); rng = np.random.default_rng(9)
    for i in range(300):
        d = rng.permutation(52)[:9]; play_hand([bot, opp] if i%2==0 else [opp, bot], d, hand_id=i, rules=ANTE_UP)
def act(hole, hist, seat, pot, tc, comm, stacks, mn, mx):
    bot.hand = None
    v = View(seat=seat, hole=hole, board=(), street=0, pot=pot, to_call=tc, committed=comm, stacks=stacks, min_raise_to=mn, max_raise_to=mx, history=hist, hand_id=99999, rules=ANTE_UP)
    a = bot.act(v); return a.kind + (str(a.amount) if a.kind=='r' else '')
rows = {}
for spot in ['sb', 'bb_vs_open300', 'bb_vs_limp']:
    out = {}
    for cls in range(169):
        h = class_combos(cls)[0]
        if spot == 'sb': r = act(h, [], 0, 250, 50, (50,100), (2900,2850), 200, 450)
        elif spot == 'bb_vs_limp': r = act(h, [(0,0,'call',50)], 1, 300, 0, (100,100), (2850,2850), 200, 400)
        else: r = act(h, [(0,0,'raise',300)], 1, 550, 200, (300,100), (2650,2850), 500, 1150)
        out[cls] = r
    print(spot)
    for row in range(13):
        print(' '.join(f"{out[row*13+c]:>5}" for c in range(13)))
