import sys, importlib.util, numpy as np, collections
sys.path.insert(0,'/home/claude/poker-lab')
from pokerlab.engine import play_hand
from pokerlab.lab.variants import ANTE_UP as rules
from pokerlab.lab.baselines import make_baseline
from pokerlab.lab.api import preflop_percentile
path=sys.argv[1]; n=int(sys.argv[2]); on=sys.argv[3]
spec=importlib.util.spec_from_file_location('b',path); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
me=m.Bot(); op=make_baseline(on,seed=3)
st=collections.defaultdict(collections.Counter)
orig=me.act
def wrap(v):
    a=orig(v)
    if v.street==0:
        node=('SB' if v.seat==0 else 'BB')+str(len(v.history))
        b=int(preflop_percentile(v)*5)
        st[node,b][a.kind+(str(a.amount) if a.kind=='r' else '')]+=1
    else:
        st['post%d'%v.street, 'face' if v.to_call else 'open'][a.kind]+=1
    return a
me.act=wrap
rng=np.random.default_rng(7)
for h in range(n):
    deck=rng.permutation(52); side=h%2
    ag=[me,op] if side==0 else [op,me]
    r=play_hand(ag,deck,hand_id=h,rules=rules)
    me.hand_over(r,side)
for k in sorted(st, key=str): print(k, dict(st[k]))
print(me.cnt)
