import sys, importlib.util, numpy as np, collections
sys.path.insert(0,'/home/claude/poker-lab')
from pokerlab.engine import play_hand
from pokerlab.cards import eval_hand
from pokerlab.lab.variants import ANTE_UP as rules
from pokerlab.lab.baselines import make_baseline
path=sys.argv[1]; n=int(sys.argv[2]); ons=sys.argv[3].split(',')
spec=importlib.util.spec_from_file_location('b',path); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
for on in ons:
  rec=collections.defaultdict(list)
  for side in (0,1):
    me=m.Bot(); op=make_baseline(on,seed=3)
    rng=np.random.default_rng(5)
    origeq=me.make_eq; origact=me.act
    cur={}
    def wq(v):
        f=origeq(v); cur['e']=f(0,1.01); return f
    def wa(v):
        a=origact(v)
        if a.kind=='c' and v.to_call>0 and v.to_call>=v.stacks[v.seat]*0.9:
            cur['call']=(v.street,cur['e'])
        elif a.kind=='c' and v.to_call>0:
            cur.setdefault('calls',[]).append((v.street,cur['e'],v.to_call/(v.pot+v.to_call)))
        return a
    me.make_eq=wq; me.act=wa
    for h in range(n):
        cur.clear()
        deck=rng.permutation(52)
        ag=[me,op] if side==0 else [op,me]
        r=play_hand(ag,deck,hand_id=h,rules=rules)
        me.hand_over(r,side)
        if 'call' in cur:
            b=np.array(r.board,dtype=np.int64)
            a=eval_hand(*r.holes[side],b); o=eval_hand(*r.holes[1-side],b)
            w=1.0 if a>o else 0.5 if a==o else 0.0
            rec[cur['call'][0]].append((cur['call'][1],w))
  for k in sorted(rec):
    x=np.array(rec[k]); print(on,'allin-call street',k,len(x),'pred',x[:,0].mean().round(3),'real',x[:,1].mean().round(3))
