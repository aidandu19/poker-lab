import numpy as np
from pokerlab.solver.equity_matrix import load
E,W=load()
q=np.clip(np.round(E*255),0,255).astype(np.uint8)
open('/home/claude/poker-lab/arena/work/g2fresh-montecarlo/eqhex.txt','w').write(q.tobytes().hex())
print(E.shape, E[0,0], E[0,168], E[168,0], W[0,:3], np.abs(E+E.T-1).max())
