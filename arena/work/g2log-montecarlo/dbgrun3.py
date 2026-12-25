import sys, collections, numpy as np
opp = sys.argv[1]
sys.argv = [sys.argv[0], "arena/work/g2log-montecarlo/dbg3.py", opp, sys.argv[2], "557"]
src = open("arena/work/g2log-montecarlo/diag.py").read().split("inn = a1.inner")[0]
src = src.replace("    tot.append(", "    holes[2*i] = r1.holes[1]; holes[2*i+1] = r2.holes[0]\n    tot.append(")
holes = {}
exec(src)
rows = []
for inn in (a1.inner, a2.inner):
    for hid, st, s, kind, aggr, po, tr, rs, m, br in inn.obs:
        h = holes[hid]; a, c = min(h), max(h)
        combo = int(a * (103 - a) // 2 + c - a - 1)
        rows.append((kind, s[combo] - rs * aggr, po + m, tr, s[combo] - 0.02 * aggr - po))
print("final TR %.3f RS %.3f M %.3f br %.3f" % (inn.TR, inn.RS, inn.M, inn.br))
for k in ("fold", "call", "raise"):
    v = np.array([r[1] for r in rows if r[0] == k]); d = np.array([r[4] for r in rows if r[0] == k])
    if len(v): print(k, len(v), "s_eff quantiles", np.round(np.quantile(v, [0.1, 0.25, 0.5, 0.75, 0.9]), 2), "s-po", np.round(np.quantile(d, [0.1, 0.5, 0.9]), 2))
