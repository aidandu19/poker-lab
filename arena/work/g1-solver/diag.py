import sys, importlib.util, numpy as np
from collections import defaultdict
path, opp, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
spec=importlib.util.spec_from_file_location('b',path); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
from pokerlab.engine import play_hand
from pokerlab.lab.variants import ANTE_UP as rules
from pokerlab.lab.baselines import make_baseline
rng=np.random.default_rng(99)
agg=defaultdict(lambda:[0,0])
bots=[m.Bot(), m.Bot()]; o=[make_baseline(opp,1), make_baseline(opp,2)]
def cat(rec, me):
    pf=[a for a in rec.actions if a.get('street')==0 and a.get('kind') in ('call','raise','check','fold')]
    s=''.join(('M' if a['seat']==me else 'o')+a['kind'][0] for a in pf)
    end=max(a.get('street',0) for a in rec.actions)
    return ('SB ' if me==0 else 'BB ')+s[:8]+(' sd' if rec.showdown else ' st%d'%end)
for h in range(n):
    d=rng.permutation(52)
    r=play_hand([bots[0],o[0]],d,hand_id=h,rules=rules,record_notes=False); k=cat(r,0); agg[k][0]+=r.payoff[0]; agg[k][1]+=1
    r=play_hand([o[1],bots[1]],d,hand_id=h,rules=rules,record_notes=False); k=cat(r,1); agg[k][0]+=r.payoff[1]; agg[k][1]+=1
tot=sum(v[0] for v in agg.values())
print('total bb/100', tot/(2*n))
for k,v in sorted(agg.items(), key=lambda kv: kv[1][0]):
    if v[1]>=8: print('%-28s n=%4d  sum=%8.0f bb  avg=%6.2f bb'%(k,v[1],v[0]/100,v[0]/v[1]/100))
