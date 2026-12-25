import sys, collections, numpy as np
opp = sys.argv[1]
sys.argv = [sys.argv[0], "arena/work/g2log-montecarlo/dbg2.py", opp, sys.argv[2], "556"]
src = open("arena/work/g2log-montecarlo/diag.py").read().split("inn = a1.inner")[0]
src = src.replace("    tot.append(", "    holes[2*i] = r1.holes[1]; holes[2*i+1] = r2.holes[0]\n    tot.append(")
holes = {}
exec(src)
rows = collections.defaultdict(list)
for inn in (a1.inner, a2.inner):
    for hid, st, s, w, aggr, bet, pred, tv, rs, b in inn.obs:
        h = holes[hid]; a, c = min(h), max(h)
        combo = int(a * (103 - a) // 2 + c - a - 1)
        st_true = s[combo]
        below = st_true - rs * aggr < tv
        rows[st].append((bet, pred, below, (w * s).sum(), st_true, b))
for st, v in sorted(rows.items()):
    v = np.array(v, float)
    bl = v[v[:, 2] == 1]
    print(f"street {st} n={len(v)} bet rate {v[:,0].mean():.2f} pred {v[:,1].mean():.2f} | below-TV n={len(bl)} bet rate {bl[:,0].mean():.2f} | "
          f"mean model s {v[:,3].mean():.3f} true s {v[:,4].mean():.3f} b {v[:,5].mean():.2f}")
