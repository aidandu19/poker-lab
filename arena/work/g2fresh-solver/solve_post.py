import sys, json, time
import numpy as np
sys.path.insert(0, '/home/claude/poker-lab/arena/work/g2fresh-solver')
from cfr import build, Solver, SIZES

B = json.load(open('/home/claude/poker-lab/arena/work/g2fresh-solver/buckets.json'))
ITERS = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
EPS = float(sys.argv[2]) if len(sys.argv) > 2 else 0.01
SPRS = [0.6, 1.2, 2.5, 5.0, 10.0]
P = 1000  # pot units at street start
out = {}
t = time.time()
for st in ('1', '2', '3'):
    M = np.array(B[st]['M'])
    N = M.shape[0]
    W = np.ones((N, N)) / N
    for spr in SPRS:
        stack = int(spr * P)
        # player 0 = IP (SB), player 1 = OOP (BB) acts first
        root = build([0, 0], [P // 2, P // 2], [stack, stack], 1, SIZES['post'], 100)
        s = Solver(root, W, lambda nd: M, N, N)
        s.eps = EPS
        s.run(ITERS)
        ex = s.exploit()
        tab = {}
        for nd in s.dec:
            # store actions as fractions: raise label -> raise size / pot-after-call
            com, tot = nd['com'], nd['tot']
            p = nd['p']
            pac = sum(tot) + (com[1 - p] - com[p])
            acts = []
            for a, _ in nd['acts']:
                if a[0] == 'r':
                    amt = int(a[1:])
                    acts.append([a + ',', round((amt - com[1 - p]) / pac, 3)])
                else:
                    acts.append([a, 0])
            tab[nd['hist']] = {'p': p, 'acts': acts, 'probs': np.round(s.avg(nd), 2).tolist()}
        out['%s_%s' % (st, spr)] = tab
        print(st, spr, 'nodes', len(s.dec), 'exploit %.4f pots' % ((ex[0] + ex[1]) / P),
              'OOP root', tab['']['acts'], np.round(np.array(tab['']['probs']).mean(0), 2))
json.dump(out, open('/home/claude/poker-lab/arena/work/g2fresh-solver/post.json', 'w'))
print('time', time.time() - t)
