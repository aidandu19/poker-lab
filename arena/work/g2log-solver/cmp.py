import sys, numpy as np
sys.path.insert(0, '.')
import pf
A = np.load('deals_1.npz')
edges = [np.quantile(A['E'][:, 0, s], np.linspace(0, 1, 13)[1:-1]) for s in range(3)]
for (nm, lo, hi, te, ag, ip) in [('tag', .12, .62, 450, 1, 1), ('tag', 0, .62, 300, 0, 0), ('nit', 0, .32, 350, 0, 0), ('lag', 0.2, 0.78, 450, 1, 1), ('maniac', 0, .97, 400, 0, 0)]:
    out = []
    for hr in (1, 2):
        pf.RAISE_SIZES = ((0.25, 'z'), (0.5, 'y')) if hr == 1 else ((0.0, 'n'), (0.25, 'z'), (0.5, 'y'))
        m = (A['PCT'][:, 1] >= lo) & (A['PCT'][:, 1] < hi)
        S = pf.Solver(pf.Model(nm), A['E'][m, 0], A['E'][m, 1], A['SD'][m], edges)
        v, _ = S.solve(pf.make_root(te, ag, ip), iters=3)
        out.append(round(v.mean() / 100, 3))
    print(nm, te, out, flush=True)
