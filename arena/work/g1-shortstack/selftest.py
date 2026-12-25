import sys, time, importlib.util, numpy as np
sys.path.insert(0,'/home/claude/poker-lab')
from pokerlab.engine import play_hand
from pokerlab.lab.variants import ANTE_UP
from pokerlab.lab.baselines import make_baseline
spec=importlib.util.spec_from_file_location('b',sys.argv[1]); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
n=int(sys.argv[2]) if len(sys.argv)>2 else 100
rng=np.random.default_rng(int(sys.argv[3]) if len(sys.argv)>3 else 1)
for opp in sys.argv[4].split(',') if len(sys.argv)>4 else ['station','maniac','nit','tag']:
    tot=0; t=time.time()
    a,b=m.Bot(),m.Bot(); oa,ob=make_baseline(opp,1),make_baseline(opp,2)
    for i in range(n):
        d=rng.permutation(52)
        tot+=play_hand([a,oa],d,hand_id=i,rules=ANTE_UP).payoff[0]
        tot+=play_hand([ob,b],d,hand_id=i,rules=ANTE_UP).payoff[1]
    print(opp, round(tot/100/(2*n)*100,1),'bb/100', round(time.time()-t,1),'s')
