import sys, importlib.util, numpy as np, collections
sys.path.insert(0,'/home/claude/poker-lab')
from pokerlab.engine import play_hand
from pokerlab.lab.variants import ANTE_UP
from pokerlab.lab.baselines import make_baseline
spec=importlib.util.spec_from_file_location("b",sys.argv[1]); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
N=int(sys.argv[2]); opp=sys.argv[3]
rng=np.random.default_rng(5); agg=collections.defaultdict(lambda:[0,0])
A=m.Bot(); B=m.Bot(); O1=make_baseline(opp,1); O2=make_baseline(opp,2)
def line(rec,me):
    pre=[('H' if a['seat']==me else 'V')+a['kind'][0] for a in rec.actions if a.get('street')==0 and 'seat' in a and a['kind']!='post']
    st=max(a.get('street',0) for a in rec.actions)
    return ('SB ' if me==0 else 'BB ')+'-'.join(pre)+(' |sd' if rec.showdown else (' |st%d'%st))
for i in range(N):
    d=rng.permutation(52)
    r=play_hand([A,O1],d,rules=ANTE_UP,hand_id=i); k=line(r,0); agg[k][0]+=r.payoff[0]; agg[k][1]+=1
    r=play_hand([O2,B],d,rules=ANTE_UP,hand_id=i); k=line(r,1); agg[k][0]+=r.payoff[1]; agg[k][1]+=1
tot=sum(v[0] for v in agg.values())
print(opp,'bb/100 %.1f'%(tot/(2*N)))
for k,v in sorted(agg.items(), key=lambda kv: kv[1][0])[:12]+[('---',[0,0])]+sorted(agg.items(), key=lambda kv: -kv[1][0])[:8]:
    print('%-40s n=%5d  bb=%8.1f'%(k,v[1],v[0]/100))
