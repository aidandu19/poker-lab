import sys, importlib.util, numpy as np
sys.path.insert(0,'/home/claude/poker-lab')
from pokerlab.engine import play_hand
from pokerlab.cards import card_str
from pokerlab.lab.variants import ANTE_UP as rules
from pokerlab.lab.baselines import make_baseline
spec=importlib.util.spec_from_file_location('b',sys.argv[1]); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
me=m.Bot(); op=make_baseline(sys.argv[2],seed=3); rng=np.random.default_rng(2)
orig=me.hand_over
shown=0
def ho(r,s):
    global shown
    oh=r.holes[1-s]
    if r.showdown and me.events and shown<25:
        ci=m.CIDX[(min(oh),max(oh))]
        print([card_str(c) for c in oh],[card_str(c) for c in r.board],[(round(float(q[ci]),2),round(fr,2),ph) for q,fr,ph in me.events])
        shown+=1
    orig(r,s)
me.hand_over=ho
for h in range(400):
    side=h%2; ag=[me,op] if side==0 else [op,me]
    r=play_hand(ag,rng.permutation(52),hand_id=h,rules=rules); me.hand_over(r,side)
