import numpy as np
from pokerlab.solver.equity_matrix import load
from pokerlab.agents.styles import PREFLOP_PCT, _combos
E,W=load()
Q=[0.03,0.06,0.1,0.15,0.2,0.3,0.4,0.5,0.6,0.7,0.85,1.0]
mid=PREFLOP_PCT-_combos/1326/2
T=np.zeros((169,len(Q)))
for k,q in enumerate(Q):
    inc=(mid<=q).astype(float)
    T[:,k]=(E*W*inc).sum(1)/((W*inc).sum(1)+1e-9)
with open('arena/work/g2fresh-equity/tables.py','w') as f:
    f.write("PCT=%s\n"%[round(float(x),4) for x in PREFLOP_PCT])
    f.write("QS=%s\n"%Q)
    f.write("EQT=%s\n"%[[round(float(x),3) for x in r] for r in T])
print(T[0],T[168])
