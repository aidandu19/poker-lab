import sys, importlib.util, numpy as np, collections
sys.path.insert(0,'/home/claude/poker-lab')
from pokerlab.engine import play_hand
from pokerlab.lab.variants import ANTE_UP as rules
from pokerlab.lab.baselines import make_baseline
path=sys.argv[1]; n=int(sys.argv[2]); on=sys.argv[3]
spec=importlib.util.spec_from_file_location('b',path); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
agg=collections.defaultdict(lambda:[0,0])
tot=0
for side in (0,1):
  me=m.Bot(); op=make_baseline(on,seed=3)
  rng=np.random.default_rng(11)
  for h in range(n):
    deck=rng.permutation(52)
    ag=[me,op] if side==0 else [op,me]
    r=play_hand(ag,deck,hand_id=h,rules=rules)
    me.hand_over(r,side)
    acts=[a for a in r.actions if 'seat' in a and a['kind']!='post']
    last=acts[-1]
    end=('SD' if r.showdown else ('meF' if last['seat']==side else 'opF'))+str(last['street'])
    k=('SB' if side==0 else 'BB',end)
    agg[k][0]+=r.payoff[side]; agg[k][1]+=1; tot+=r.payoff[side]
for k in sorted(agg): print(k, agg[k][1], round(agg[k][0]/100/(2*n)*100,1))
print('total bb/100', tot/100/(2*n)*100)
