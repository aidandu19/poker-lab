import sys, importlib.util, numpy as np
sys.path.insert(0,'/home/claude/poker-lab')
from pokerlab.engine import play_hand
from pokerlab.lab.variants import ANTE_UP as rules
from pokerlab.lab.baselines import make_baseline
spec=importlib.util.spec_from_file_location('b',sys.argv[1]); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
for on in sys.argv[2].split(','):
  me=m.Bot(); op=make_baseline(on,seed=3); rng=np.random.default_rng(2)
  orig=me.hand_over; L=[[],[]]
  def ho(r,s):
    oh=r.holes[1-s]
    if oh is not None and me.events and r.hand_id==me.hid:
        ci=m.CIDX[(min(oh),max(oh))]
        for q,fr,ph in me.events: L[ph].append((float(q[ci]),fr))
    orig(r,s)
  me.hand_over=ho
  for h in range(600):
    side=h%2; ag=[me,op] if side==0 else [op,me]
    r=play_hand(ag,rng.permutation(52),hand_id=h,rules=rules); me.hand_over(r,side)
  out=[]
  for ph in (0,1):
    x=np.array(L[ph]); q,fr=x[:,0],x[:,1]
    thr=np.minimum(0.95,np.maximum(2*fr,fr+0.3))
    b2=(q>thr).mean()/(1-thr).mean()
    out.append('ph%d n%d meanq %.2f meanfr %.2f b_out %.2f'%(ph,len(q),q.mean(),fr.mean(),b2))
  print(on,' | '.join(out))
