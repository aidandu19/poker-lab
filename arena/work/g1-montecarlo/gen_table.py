import numpy as np, sys
sys.path.insert(0, "/home/claude/poker-lab")
from pokerlab.solver.equity_matrix import load
E, W = load()
q = np.clip(np.round(E * 255), 0, 255).astype(np.uint8)
open("eqtable.txt", "w").write(q.tobytes().hex())
print(E.shape, len(q.tobytes().hex()))
