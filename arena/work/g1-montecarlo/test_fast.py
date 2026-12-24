import sys, time
import numpy as np
from evalcore import *
rng = np.random.default_rng(2)
bad = 0
for trial in range(400):
    R = 8
    boards = np.array([rng.permutation(52)[:5] for _ in range(R)])
    if trial % 3 == 0:  # force suited boards
        for r in range(R):
            cards = rng.permutation(13)[:5] * 4 + rng.integers(4)
            if trial % 2: cards[4] = (cards[4] & ~3) | ((cards[4] + 1) & 3)
            boards[r] = cards
    if trial % 5 == 0:  # paired boards
        for r in range(R):
            rk = rng.integers(13, size=3)
            boards[r] = [rk[0]*4, rk[0]*4+1, rk[1]*4, rk[1]*4+2, rk[2]*4+3] if rk[0]!=rk[1] else boards[r]
    idx = np.arange(NC)
    a = eval_batch(boards, idx); b = eval32(boards, idx)
    # only compare valid combos (no overlap)
    for r in range(R):
        bm = 0
        for c in boards[r]: bm |= 1 << int(c)
        if len(set(boards[r].tolist())) < 5: continue
        v = (COMBO_MASK & bm) == 0
        bad += int((a[r][v] != b[r][v]).sum())
print("bad", bad)
boards = np.array([rng.permutation(52)[:5] for _ in range(40)])
idx = np.arange(1081)
t = time.perf_counter()
for _ in range(20): eval32(boards, idx)
print("fast ms 40x1081", (time.perf_counter()-t)/20*1000)
t = time.perf_counter()
for _ in range(20): eval_batch(boards, idx)
print("old ms 40x1081", (time.perf_counter()-t)/20*1000)
