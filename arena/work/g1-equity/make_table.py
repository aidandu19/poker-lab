# Offline: equity of each of 169 preflop classes vs top-x% of hands (by preflop percentile), x = 0.05..1.0
import numpy as np, sys
from numba import njit
sys.path.insert(0, '/home/claude/poker-lab')
from pokerlab.cards import eval_hand, hand_class, class_combos
from pokerlab.lab.api import preflop_percentile

combos = [(a, b) for a in range(52) for b in range(a + 1, 52)]
CA = np.array([c[0] for c in combos]); CB = np.array([c[1] for c in combos])
PCT = np.array([preflop_percentile((a, b)) for a, b in combos])

@njit(cache=True)
def run(h0, h1, CA, CB, PCT, n, out_sum, out_cnt):
    full = np.empty(5, np.int64)
    for _ in range(n):
        ci = np.random.randint(len(CA))
        a = CA[ci]; b = CB[ci]
        if a == h0 or a == h1 or b == h0 or b == h1:
            continue
        k = 0
        while k < 5:
            c = np.random.randint(52)
            if c == h0 or c == h1 or c == a or c == b:
                continue
            dup = False
            for j in range(k):
                if full[j] == c:
                    dup = True
            if dup:
                continue
            full[k] = c
            k += 1
        me = eval_hand(h0, h1, full); op = eval_hand(a, b, full)
        o = 1.0 if me > op else (0.5 if me == op else 0.0)
        bin_ = int(PCT[ci] * 20 - 1e-9)
        out_sum[bin_] += o; out_cnt[bin_] += 1

rows = []
for cls in range(169):
    s = np.zeros(20); c = np.zeros(20)
    reps = class_combos(cls)
    for (h0, h1) in reps[:3]:
        run(h0, h1, CA, CB, PCT, 400000, s, c)
    cs = np.cumsum(s); cc = np.cumsum(c)
    rows.append([round(float(cs[k] / cc[k]), 3) for k in range(20)])
print("EQT = " + repr(rows))
