import sys, time, importlib.util, numpy as np
from pokerlab.lab.gate import check_file
path = sys.argv[1]
print(check_file(path))
spec=importlib.util.spec_from_file_location('b',path); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
from pokerlab.engine import play_hand
from pokerlab.lab.variants import ANTE_UP as rules
from pokerlab.lab.baselines import make_baseline
hit=[0,0]
orig=m.Bot._postflop
def wrap(self, v):
    k,tab=self._ms_key(v); hit[0]+= k in tab; hit[1]+=1
    return orig(self, v)
m.Bot._postflop=wrap
rng=np.random.default_rng(3)
for opp in ['station','maniac','tag','lag','solver']:
    tot=0; t0=time.time(); n=int(sys.argv[2]) if len(sys.argv)>2 else 150
    bots=[m.Bot(), m.Bot()]; o=[make_baseline(opp,1), make_baseline(opp,2)]
    for h in range(n):
        d=rng.permutation(52)
        r=play_hand([bots[0],o[0]],d,hand_id=h,rules=rules,record_notes=False); tot+=r.payoff[0]
        r=play_hand([o[1],bots[1]],d,hand_id=h,rules=rules,record_notes=False); tot+=r.payoff[1]
    print(opp, 'bb/100', round(tot/(2*n),1), 'time', round(time.time()-t0,1))
print('ms hit rate', hit[0]/max(1,hit[1]), hit)
