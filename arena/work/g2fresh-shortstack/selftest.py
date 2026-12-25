import sys, time, importlib.util, numpy as np
sys.path.insert(0,'/home/claude/poker-lab')
from pokerlab.engine import play_hand
from pokerlab.lab.variants import ANTE_UP
from pokerlab.lab.baselines import make_baseline
spec=importlib.util.spec_from_file_location("b",sys.argv[1]); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
N=int(sys.argv[2]) if len(sys.argv)>2 else 150
for opp in sys.argv[3].split(','):
    rng=np.random.default_rng(1); tot=0; t=0; nd=0
    A=m.Bot(); B=m.Bot(); O1=make_baseline(opp,1); O2=make_baseline(opp,2)
    orig=A.act
    def timed(v, f=orig):
        global t, nd
        s=time.perf_counter(); r=f(v); t+=time.perf_counter()-s; nd+=1; return r
    A.act=timed
    for i in range(N):
        d=rng.permutation(52)
        tot+=play_hand([A,O1],d,rules=ANTE_UP,hand_id=i).payoff[0]
        tot+=play_hand([O2,B],d,rules=ANTE_UP,hand_id=i).payoff[1]
    print(opp, "bb/100=%.1f"%(tot/100/(2*N)*100), "ms/dec=%.2f"%(1000*t/max(nd,1)))
