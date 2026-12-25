import numpy as np
from pokerlab.cards import equity_vs_random, river_strength
rng = np.random.default_rng(5)
out = {}
for st, nb in ((1, 3), (2, 4), (3, 5)):
    vals = []
    for _ in range(6000):
        d = rng.permutation(52)
        b = np.array(d[2:2 + nb], dtype=np.int64)
        if st == 3:
            vals.append(river_strength(int(d[0]), int(d[1]), b))
        else:
            vals.append(equity_vs_random(int(d[0]), int(d[1]), b, 150))
    q = np.quantile(vals, np.linspace(0, 1, 41))
    out[st] = [round(float(x), 4) for x in q]
with open("cdf_table.py", "w") as f:
    f.write("CDF = %r\n" % out)
print(out)
