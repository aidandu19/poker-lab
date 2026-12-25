import sys, numpy as np
sys.path.insert(0, '.')
import pf
nb = int(sys.argv[1]); pf.NB = nb
A = np.load('deals_1.npz'); B = np.load('deals_2.npz')
edges = [np.quantile(A['E'][:, 0, s], np.linspace(0, 1, nb + 1)[1:-1]) for s in range(3)]
for (nm, lo, hi, te, ag, ip) in [('tag', .12, .62, 450, 1, 1), ('tag', 0, .62, 300, 0, 0), ('station', .2, .8, 150, 0, 0), ('lag', 0.2, 0.78, 450, 1, 1)]:
    res = []
    for P, Q in ((A, B), (B, A)):
        m = (P['PCT'][:, 1] >= lo) & (P['PCT'][:, 1] < hi)
        S = pf.Solver(pf.Model(nm), P['E'][m, 0], P['E'][m, 1], P['SD'][m], edges)
        v, _ = S.solve(pf.make_root(te, ag, ip), iters=3)
        mq = (Q['PCT'][:, 1] >= lo) & (Q['PCT'][:, 1] < hi)
        S2 = pf.Solver(pf.Model(nm), Q['E'][mq, 0], Q['E'][mq, 1], Q['SD'][mq], edges)
        S2.fixed = S.strat
        v2, _ = S2.solve(pf.make_root(te, ag, ip), iters=1)
        S3 = pf.Solver(pf.Model(nm), Q['E'][mq, 0], Q['E'][mq, 1], Q['SD'][mq], edges)
        v3, _ = S3.solve(pf.make_root(te, ag, ip), iters=3)
        res.append((v.mean() / 100, v2.mean() / 100, v3.mean() / 100))
    print(nm, te, 'NB', nb, 'in-sample, out-of-sample, other-in-sample', np.round(np.mean(res, 0), 3), flush=True)
