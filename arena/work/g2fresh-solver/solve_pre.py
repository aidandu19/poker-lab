import sys, json, time
import numpy as np
sys.path.insert(0, '/home/claude/poker-lab/arena/work/g2fresh-solver')
from cfr import build, Solver, SIZES, nodes
from pokerlab.solver.equity_matrix import load

E, W = load()
D_IP = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
MODE = sys.argv[4] if len(sys.argv) > 4 else 'sym'
OUT = sys.argv[5] if len(sys.argv) > 5 else 'pre.json'
ITERS = int(sys.argv[2]) if len(sys.argv) > 2 else 1500

root = build([50, 100], [100, 150], [2950, 2900], 0, SIZES['pre'], 100)


def share(node):
    t0, t1 = node['tot']
    stk = node['stk']
    if min(stk) == 0:
        return E
    spr = min(stk) / (t0 + t1)
    k = min(1.0, spr / 3.0)
    if MODE == 'oop':
        eo = 1 - E
        return 1 - eo * (1 - k * D_IP * (1 - eo))
    d = D_IP * k
    return np.clip(E + d * 4 * E * (1 - E), 0, 1)


s = Solver(root, W, share, 169, 169)
s.eps = float(sys.argv[3]) if len(sys.argv) > 3 else 0.02
t = time.time()
for k in range(ITERS // 250):
    s.run(250) if k == 0 else None
    break
s.run(ITERS)
print('time', time.time() - t, 'exploit (bb/hand)', [x / 100 for x in s.exploit()])

out = {}
for nd in s.dec:
    out[nd['hist']] = {'p': nd['p'], 'acts': [a for a, _ in nd['acts']],
                       'probs': np.round(s.avg(nd), 3).tolist(),
                       'com': nd['com'], 'tot': nd['tot']}
json.dump(out, open('/home/claude/poker-lab/arena/work/g2fresh-solver/' + OUT, 'w'))
# summary
from pokerlab.cards import class_name
w = W.sum(1)
for h, nd in out.items():
    if h.count(',') <= 1:
        P = np.array(nd['probs'])
        print(repr(h), nd['acts'], np.round((P * w[:, None]).sum(0) / w.sum(), 3))
for key in ('r250,', 'r400,'):
    P = np.array(out[key]['probs'])
    print(key, 'BB fold hands:', len([i for i in range(169) if P[i, 0] > 0.5]), [class_name(i) for i in range(169) if P[i, 0] > 0.5][:40])
