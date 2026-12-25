import sys, numpy as np, json
sys.path.insert(0, '/home/claude/poker-lab')
from pokerlab.agents.cfr_agent import CFRAgent
from pokerlab.agents.styles import StyleAgent
from pokerlab.engine import View
from pokerlab.lab.variants import ANTE_UP
from pokerlab.solver.abstraction import bucket_for
from pokerlab.cards import equity_vs_random
a = CFRAgent(name='s'); t = a.tree
tag = StyleAgent('tag')
rng = np.random.default_rng(4)
def dist(v):
    node = a._walk(v)
    if node is None:
        act = tag.act(v)
        return {'f': float(act.kind == 'f'), 'c': float(act.kind == 'c'), 'r': float(act.kind == 'r')}, 0.66, True
    b = bucket_for(v.hole, np.array(v.board, np.int64), a.edges)
    if isinstance(b, tuple): b = b[0]
    na = t.nact[node]
    p = a.policy[t.info_base[node] + b, :na].astype(float); p /= p.sum()
    out = {'f': 0.0, 'c': 0.0, 'r': 0.0}; fr = 0.0
    for k in range(na):
        lab = a._label(node, k)
        key = 'f' if lab == 'fold' else ('c' if lab in ('call', 'check') else 'r')
        out[key] += p[k]
        if key == 'r':
            f = a._abs_frac(node, k); fr += p[k] * min(f, 1.0)
    return out, fr / max(out['r'], 1e-9), False

def run(sit, street, n):
    rows = []
    for i in range(n):
        d = rng.permutation(52)[:9]
        hole = (int(d[0]), int(d[1])); board = tuple(int(x) for x in d[4:4 + [0, 3, 4, 5][street]])
        if sit in ('ip_chk', 'ip_bet'):   # solver SB opened 250, we called
            seat = 0; hist = [(0, 0, 'raise', 250), (0, 1, 'call', 150)]; pot = 600
        else:                            # we SB opened 400, solver called
            seat = 1; hist = [(0, 0, 'raise', 400), (0, 1, 'call', 300)]; pot = 900
        for st in range(1, street):
            hist += [(st, 1, 'check', 0), (st, 0, 'check', 0)]
        stacks = [3000 - pot // 2] * 2
        if sit == 'ip_chk':
            hist += [(street, 1, 'check', 0)]; to_call = 0; comm = (0, 0)
        elif sit == 'oop_first':
            to_call = 0; comm = (0, 0)
        elif sit == 'ip_bet':
            b = int(0.6 * pot); hist += [(street, 1, 'bet', b)]; to_call = b; comm = (0, b)
        elif sit == 'oop_bet':
            b = int(0.6 * pot); hist += [(street, 1, 'check', 0), (street, 0, 'bet', b)]; to_call = b; comm = (b, 0)
        st_ = list(stacks)
        if to_call:
            st_[1 - seat] -= to_call
        p_ = pot + to_call
        mx = min(st_[seat] + comm[seat], comm[1 - seat] + p_ + to_call) if True else 0
        mn = min(comm[1 - seat] + max(100, to_call), mx)
        v = View(seat=seat, hole=hole, board=board, street=street, pot=p_, to_call=to_call, committed=comm,
                 stacks=tuple(st_), min_raise_to=mn, max_raise_to=mx, history=hist, hand_id=0, rules=ANTE_UP)
        dd, fr, off = dist(v)
        e = equity_vs_random(hole[0], hole[1], np.array(board, np.int64), 200)
        rows.append((float(e), dd['f'], dd['c'], dd['r'], fr, off))
    return np.array(rows)
res = {}
for sit in ('ip_chk', 'ip_bet', 'oop_first', 'oop_bet'):
    for street in (1, 2, 3):
        R = run(sit, street, 500)
        bins = np.clip((R[:, 0] * 10).astype(int), 0, 9)
        tab = [[float(R[bins == b, j].mean()) if (bins == b).any() else float('nan') for j in (1, 2, 3)] for b in range(10)]
        res['%s_%d' % (sit, street)] = tab
        print(sit, street, 'off%%=%.2f' % R[:, 5].mean(), 'f/c/r', R[:, 1:4].mean(0).round(2), 'betfrac %.2f' % np.nanmean(np.where(R[:, 3] > 0, R[:, 4], np.nan)))
        print('   r by e-bin', [round(x[2], 2) for x in tab], ' f by bin', [round(x[0], 2) for x in tab])
json.dump(res, open('solverpost.json', 'w'))
