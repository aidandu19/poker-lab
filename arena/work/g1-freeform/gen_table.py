import numpy as np, sys
sys.path.insert(0, '/home/claude/poker-lab')
z = np.load('/home/claude/poker-lab/data/preflop_equity.npz')
E = z['E'].astype(np.float64)
q = np.clip(np.round(E * 255), 0, 255).astype(np.uint8)
iu = np.triu_indices(169)
h = q[iu].tobytes().hex()
open('eq_table.txt', 'w').write(h)
print(len(h))
