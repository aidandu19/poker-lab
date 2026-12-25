"""Preflop restricted Nash response: opponent is, with prob PFIX, a field-average preflop model
(percentile thresholds averaged from the style bots), otherwise a free CFR player.
Two solves: restricted BB (keep SB nodes) and restricted SB (keep BB nodes)."""
import sys, json, time
import numpy as np
sys.path.insert(0, '/home/claude/poker-lab/arena/work/g2fresh-solver')
from cfr import build, Solver, SIZES
from pokerlab.solver.equity_matrix import load
from pokerlab.agents.styles import PREFLOP_PCT

E, W = load()
D = float(sys.argv[1]); ITERS = int(sys.argv[2]); PFIX = float(sys.argv[3]); OUT = sys.argv[4]
MODEL = sys.argv[5] if len(sys.argv) > 5 else 'avg'
# per model: first-in (raise, limp), iso, then (reraise, call) by raise depth 1..5, raise index for open
MODELS = {
    'avg': ((0.6, 0.75), 0.35, [(0.15, 0.65), (0.08, 0.25), (0.05, 0.15), (0.04, 0.12), (0.04, 0.12)], 0),
    'aggro': ((0.9, 0.9), 0.6, [(0.3, 0.85), (0.17, 0.35), (0.1, 0.3), (0.1, 0.3), (0.1, 0.3)], -1),
    'passive': ((0.3, 0.95), 0.1, [(0.05, 0.85), (0.03, 0.4), (0.03, 0.3), (0.03, 0.3), (0.03, 0.3)], 0),
    'tight': ((0.5, 0.5), 0.25, [(0.1, 0.55), (0.04, 0.12), (0.03, 0.08), (0.03, 0.08), (0.03, 0.08)], 0),
}
FI, ISO, DEPTH, OPEN_IDX = MODELS[MODEL]
EPS = 0.02
n = 169


def share(node):
    t0, t1 = node['tot']
    stk = node['stk']
    if min(stk) == 0:
        return E
    k = min(1.0, min(stk) / (t0 + t1) / 3.0)
    eo = 1 - E
    return 1 - eo * (1 - k * D * (1 - eo))


def model(nd):
    labels = [a for a, _ in nd['acts']]
    nr = nd['hist'].count('r')
    to_call = nd['com'][1 - nd['p']] - nd['com'][nd['p']]
    raises = [i for i, a in enumerate(labels) if a[0] == 'r']
    S = np.zeros((n, len(labels)))
    for c in range(n):
        pct = PREFLOP_PCT[c]
        if nd['hist'] == '':
            if pct < FI[0]:
                S[c, raises[OPEN_IDX]] = 1
            elif pct < FI[1]:
                S[c, labels.index('c')] = 1
            else:
                S[c, labels.index('f')] = 1
            continue
        if to_call == 0:
            if pct < ISO and raises:
                S[c, raises[0]] = 1
            else:
                S[c, labels.index('c')] = 1
            continue
        rt, ct = DEPTH[min(nr - 1, 4)]
        if pct < rt and raises:
            S[c, raises[-1]] = 1
        elif pct < ct:
            S[c, labels.index('c')] = 1
        else:
            S[c, labels.index('f')] = 1
    return S


class PR(Solver):
    def __init__(self, root, restricted):
        self.rp = restricted
        Wt = np.concatenate([PFIX * W, (1 - PFIX) * W], 1)   # [169, 338]: cols = BB types
        self.tile = 1
        if restricted == 1:
            Solver.__init__(self, root, Wt, lambda nd: np.concatenate([share(nd)] * 2, 1), n, 2 * n)
        else:
            Solver.__init__(self, root, Wt.T.copy(), lambda nd: np.concatenate([share(nd)] * 2, 0), 2 * n, n)
        for nd in self.dec:
            if nd['p'] == restricted:
                nd['fix'] = model(nd)

    def _cfr(self, node, r, it):
        if 'fix' in node:
            node['R'][:n] = node['fix']
        return Solver._cfr(self, node, r, it)


out = {}
t = time.time()
for restricted in (1, 0):
    me = 1 - restricted
    root = build([50, 100], [100, 150], [2950, 2900], 0, SIZES['pre'], 100)
    s = PR(root, restricted)
    s.eps = EPS
    s.run(ITERS)
    for nd in s.dec:
        if nd['p'] == me or nd['hist'] not in out:
            P = s.avg(nd)[-n:]
            out[nd['hist']] = {'p': nd['p'], 'acts': [a for a, _ in nd['acts']],
                               'probs': np.round(P, 3).tolist(), 'com': nd['com'], 'tot': nd['tot']}
json.dump(out, open('/home/claude/poker-lab/arena/work/g2fresh-solver/' + OUT, 'w'))
print('time', time.time() - t)
w = W.sum(1)
for h in ('', 'c', 'r250,', 'r400,', 'cr400,', 'r250,r850,', 'r400,r1300,'):
    P = np.array(out[h]['probs'])
    print(repr(h), out[h]['acts'], np.round((P * w[:, None]).sum(0) / w.sum(), 3))
