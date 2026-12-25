import sys, numpy as np, json
sys.path.insert(0, '/home/claude/poker-lab')
from pokerlab.agents.cfr_agent import CFRAgent
from pokerlab.agents.styles import StyleAgent
from pokerlab.engine import View
from pokerlab.lab.variants import ANTE_UP
from pokerlab.cards import class_combos
from pokerlab.solver.abstraction import bucket_for
a = CFRAgent(name='s'); t = a.tree
tag = StyleAgent('tag')
def dist(v):
    node = a._walk(v)
    if node is None:
        return None
    b = bucket_for(v.hole, np.array(v.board, np.int64), a.edges)
    if isinstance(b, tuple): b = b[0]
    na = t.nact[node]
    p = a.policy[t.info_base[node] + b, :na].astype(float); p /= p.sum()
    out = {'f': 0.0, 'c': 0.0, 'r': 0.0}; sizes = {}
    for k in range(na):
        ak = t.act_kind[node, k]
        lab = a._label(node, k)
        key = 'f' if lab == 'fold' else ('c' if lab in ('call', 'check') else 'r')
        out[key] += p[k]
    return out
def tagd(v):
    act = tag.act(v)
    return {'f': float(act.kind == 'f'), 'c': float(act.kind == 'c'), 'r': float(act.kind == 'r')}
def state(hist):
    tot = [100, 150]; c = [50, 100]; last = 100
    for (st, seat, kind, amt) in hist:
        ot = 1 - seat
        if kind == 'call':
            pay = c[ot] - c[seat]; c[seat] += pay; tot[seat] += pay
        elif kind == 'raise':
            if amt - c[ot] >= last: last = amt - c[ot]
            tot[seat] += amt - c[seat]; c[seat] = amt
    seat = len(hist) % 2
    ot = 1 - seat
    to_call = c[ot] - c[seat]
    mx = min(c[seat] + 3000 - tot[seat], c[ot] + 3000 - tot[ot], c[ot] + tot[0] + tot[1] + to_call)
    can = 3000 - tot[ot] > 0 and mx > c[ot]
    mn = min(c[ot] + last, mx) if can else 0
    return seat, dict(pot=tot[0] + tot[1], to_call=to_call, committed=tuple(c), stacks=(3000 - tot[0], 3000 - tot[1]),
                      min_raise_to=mn, max_raise_to=mx if can else 0)
SPOTS = {
    'vs3bmin': [(0, 0, 'raise', 250), (0, 1, 'raise', 400)],
    'vsLR': [(0, 0, 'call', 50), (0, 1, 'raise', 250), (0, 0, 'raise', 400)],
    'vsLRbig': [(0, 0, 'call', 50), (0, 1, 'raise', 250), (0, 0, 'raise', 850)],
    'sb': [],
    'vslimp': [(0, 0, 'call', 50)],
    'vs2': [(0, 0, 'raise', 200)],
    'vs4': [(0, 0, 'raise', 400)],
    'vs3b': [(0, 0, 'raise', 250), (0, 1, 'raise', 850)],
    'vsiso': [(0, 0, 'call', 50), (0, 1, 'raise', 400)],
    'vsshove4': [(0, 0, 'raise', 400), (0, 1, 'raise', 1200), (0, 0, 'raise', 3000)],
    'vsshove2': [(0, 0, 'raise', 200), (0, 1, 'raise', 600), (0, 0, 'raise', 1900)],
}
res = {}
off = {}
for name, hist in SPOTS.items():
    seat, kw = state(hist)
    arr = np.zeros((169, 3)); no = 0
    for i in range(169):
        cs = class_combos(i)[:3]
        acc = np.zeros(3)
        for h in cs:
            v = View(seat=seat, hole=h, board=(), street=0, history=list(hist), hand_id=0, rules=ANTE_UP, **kw)
            d = dist(v)
            if d is None:
                no += 1
                d = tagd(v)
            acc += [d['f'], d['c'], d['r']]
        arr[i] = acc / len(cs)
    res[name] = arr.round(3).tolist(); off[name] = no
    W = None
    print(name, 'mean f/c/r', arr.mean(0).round(3), 'offtree', no, flush=True)
json.dump(res, open('solverfit2.json', 'w'))
