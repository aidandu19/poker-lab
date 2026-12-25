import sys, time, importlib.util, numpy as np
sys.path.insert(0,'/home/claude/poker-lab')
from pokerlab.engine import play_hand
from pokerlab.lab.variants import *
from pokerlab.lab.gate import check_file
from pokerlab.lab.baselines import make_baseline
path=sys.argv[1]; n=int(sys.argv[2]); opps=sys.argv[3].split(',')
print(check_file(path).summary())
spec=importlib.util.spec_from_file_location('b',path); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
import pokerlab.lab.variants as V
rules=[getattr(V,x) for x in dir(V) if type(getattr(V,x)).__name__=='Rules' and getattr(V,x).ante][0]
print(rules)
for on in opps:
    rng=np.random.default_rng(1)
    tot=0; tt=0; nd=0
    for side in (0,1):
        me=m.Bot(); op=make_baseline(on,seed=3)
        orig=me.act
        def timed(v):
            global tt,nd
            t=time.perf_counter(); a=orig(v); tt+=time.perf_counter()-t; nd+=1; return a
        me.act=timed
        rng=np.random.default_rng(1)
        for h in range(n):
            deck=rng.permutation(52)
            ag=[me,op] if side==0 else [op,me]
            r=play_hand(ag,deck,hand_id=h,rules=rules)
            for a,s in ((me,side),(op,1-side)):
                if hasattr(a,'hand_over'): a.hand_over(r,s)
            tot+=r.payoff[side]
    print(on, 'bb/100', round(tot/100/(2*n)*100,1), 'ms/dec', round(tt/nd*1000,2))
