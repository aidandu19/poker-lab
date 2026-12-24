import sys;sys.path.insert(0,'/home/claude/poker-lab')
import importlib.util,numpy as np, collections
from pokerlab.engine import play_hand
from pokerlab.lab.variants import ANTE_UP
from pokerlab.lab.baselines import make_baseline
spec=importlib.util.spec_from_file_location('b',sys.argv[1]);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
opp=sys.argv[2]; n=int(sys.argv[3])
rng=np.random.default_rng(99)
agg=collections.defaultdict(lambda:[0,0])
b1,b2=m.Bot(),m.Bot(); o1,o2=make_baseline(opp,1),make_baseline(opp,2)
for i in range(n):
    d=rng.permutation(52)[:9]
    for me,(ag) in ((0,[b1,o1]),(1,[o2,b2])):
        r=play_hand(ag,d,hand_id=i,rules=ANTE_UP)
        acts=[a for a in r.actions if a.get('seat') is not None and a.get('kind') not in('post',)]
        last=acts[-1]; st=last['street']
        pf=[a['kind'] for a in acts if a['street']==0]
        key=f"seat{me} {'SD' if r.showdown else ('I fold' if last['seat']==me else 'opp folds')} st{st if not r.showdown else ''} pfR{pf.count('raise')}"
        agg[key][0]+=r.payoff[me]/100; agg[key][1]+=1
for k in sorted(agg): print(f"{k:35s} n={agg[k][1]:4d} tot={agg[k][0]:8.1f}bb avg={agg[k][0]/agg[k][1]:6.2f}")
print('total bb/100', sum(v[0] for v in agg.values())/(2*n)*100)
