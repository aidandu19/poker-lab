import sys, time
sys.path.insert(0, "/home/claude/poker-lab")
import numpy as np
from evalcore import *
from pokerlab.cards import evaluate
rng = np.random.default_rng(1)
bad = 0
for trial in range(300):
    d = rng.permutation(52)
    used = set(d[:5])
    boards = np.array([d[:5]])
    idx = np.array([i for i in range(NC) if COMBOS[i,0] not in used and COMBOS[i,1] not in used])
    sc = eval_batch(boards, idx)[0]
    sel = rng.choice(len(idx), 40, replace=False)
    for j in sel:
        ref = evaluate(np.array(list(d[:5]) + list(COMBOS[idx[j]]), dtype=np.int64))
        if ref != sc[j]:
            bad += 1
print("bad", bad)
boards = np.array([rng.permutation(52)[:5] for _ in range(20)])
idx = np.arange(1081)
t=time.perf_counter()
for _ in range(20): eval_batch(boards, idx)
print("ms per 20x1081", (time.perf_counter()-t)/20*1000)
t=time.perf_counter()
for _ in range(200): eval_batch(boards[:1], idx)
print("ms per 1x1081", (time.perf_counter()-t)/200*1000)
