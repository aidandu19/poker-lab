import sys, collections, numpy as np
sys.argv = [sys.argv[0], "arena/work/g2log-montecarlo/dbg.py", sys.argv[1], sys.argv[2], "555"]
exec(open("arena/work/g2log-montecarlo/diag.py").read().split("inn = a1.inner")[0])
d = a1.inner.dbg + a2.inner.dbg
agg = collections.defaultdict(list)
for tag, l, avg in d:
    agg[tag].append((l, avg))
for tag, v in sorted(agg.items(), key=lambda kv: str(kv[0])):
    v = np.array(v)
    print(tag, len(v), "mean lik %.2f  frac<0.15 %.2f  mean avg %.2f" % (v[:, 0].mean(), (v[:, 0] < 0.15).mean(), v[:, 1].mean()))
print("u", a1.inner.u, a2.inner.u)
