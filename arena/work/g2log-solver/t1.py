import sys, time, numpy as np
sys.path.insert(0, '.')
import pf
d = np.load('deals_1.npz')
E, SD, PCT = d['E'], d['SD'], d['PCT']
edges = [np.quantile(E[:, 0, s], np.linspace(0, 1, pf.NB + 1)[1:-1]) for s in range(3)]
print([np.round(e, 3) for e in edges])
nm, lo, hi, t_each, aggr, ip = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
m = (PCT[:, 1] >= lo) & (PCT[:, 1] < hi)
S = pf.Solver(pf.Model(nm), E[m, 0], E[m, 1], SD[m], edges)
t = time.time()
for it in range(6):
    v, ch = S.solve(pf.make_root(t_each, aggr, ip), iters=1)
    print(it, 'ev', round((v.mean() - 0) / 100, 3), 'changed', ch, 'nodes', len(S.strat), round(time.time() - t, 1))
onp = [k for k in S.strat if S.wsum[k].sum() > 0]
print('on-path nodes', len(onp))
for k in sorted(onp, key=len)[:25]:
    print(repr(k), ''.join(map(str, S.strat[k])), np.round(S.wsum[k].sum() / m.sum(), 3))
