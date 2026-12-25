import numpy as np
from pokerlab.solver.equity_matrix import load
from pokerlab.agents.styles import PREFLOP_PCT
from pokerlab.cards import class_name
E,W=load()
combos=np.array([6 if len(class_name(i))==2 else (4 if class_name(i).endswith('s') else 12) for i in range(169)])
order=np.argsort(PREFLOP_PCT)
cum=PREFLOP_PCT[order]; lo=np.concatenate([[0],cum[:-1]])
GRID=[0.03,0.05,0.08,0.11,0.15,0.2,0.25,0.3,0.4,0.5,0.6,0.7,0.85,1.0]
T=np.zeros((169,len(GRID)))
for g,F in enumerate(GRID):
    w=np.zeros(169)
    for k,i in enumerate(order):
        frac=np.clip((F-lo[k])/(cum[k]-lo[k]),0,1)
        w[i]=frac
    WW=W*w[None,:]
    T[:,g]=(WW*E).sum(1)/np.maximum(WW.sum(1),1e-9)
print("GRID =",GRID)
print("EQT = [")
for i in range(169): print(" ("+",".join("%.3f"%x for x in T[i])+"),")
print("]")
