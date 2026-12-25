import sys, numpy as np
sys.path.insert(0, '/home/claude/poker-lab')
from pokerlab.agents.cfr_agent import CFRAgent
from pokerlab.engine import View
from pokerlab.lab.variants import ANTE_UP
from pokerlab.cards import class_combos, class_name
from pokerlab.solver.abstraction import bucket_for
from pokerlab.agents.styles import PREFLOP_PCT
a = CFRAgent(name='s')
t = a.tree
def dist(v):
    node = a._walk(v)
    if node is None:
        return None
    b = bucket_for(v.hole, np.array(v.board, np.int64), a.edges)
    if isinstance(b, tuple): b = b[0]
    na = t.nact[node]
    p = a.policy[t.info_base[node] + b, :na].astype(float); p /= p.sum()
    labs = [a._label(node, k) for k in range(na)]
    return dict(zip(labs, np.round(p, 2)))
def mk(seat, hole, hist, pot, to_call, comm, stacks, mn, mx):
    return View(seat=seat, hole=hole, board=(), street=0, pot=pot, to_call=to_call, committed=comm, stacks=stacks,
                min_raise_to=mn, max_raise_to=mx, history=hist, hand_id=0, rules=ANTE_UP)
for i in range(0, 169, 6):
    h = class_combos(i)[0]
    sb = dist(mk(0, h, [], 250, 50, (50, 100), (2900, 2850), 200, 400))
    vl = dist(mk(1, h, [(0, 0, 'call', 50)], 300, 0, (100, 100), (2850, 2850), 200, 400))
    vo = dist(mk(1, h, [(0, 0, 'raise', 400)], 600, 300, (400, 100), (2550, 2850), 700, 1300))
    print(class_name(i), round(PREFLOP_PCT[i], 2), sb, '| vslimp', vl, '| vs4bb', vo)
