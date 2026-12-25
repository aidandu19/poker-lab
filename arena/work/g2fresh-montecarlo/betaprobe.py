import sys, importlib.util, numpy as np
sys.path.insert(0,'/home/claude/poker-lab')
from pokerlab.engine import play_hand
from pokerlab.lab.variants import ANTE_UP as rules
from pokerlab.lab.baselines import make_baseline
spec=importlib.util.spec_from_file_location('b',sys.argv[1]); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
for on in sys.argv[3].split(','):
    me=m.Bot(); op=make_baseline(on,seed=3); rng=np.random.default_rng(2); tot=0
    for h in range(int(sys.argv[2])):
        side=h%2; ag=[me,op] if side==0 else [op,me]
        r=play_hand(ag,rng.permutation(52),hand_id=h,rules=rules); me.hand_over(r,side); tot+=r.payoff[side]
    print(on, 'beta pre %.2f post %.2f'%(me.beta(0),me.beta(1)), 'n', me.cons[0][2], me.cons[1][2], 'bb/100', round(tot/int(sys.argv[2]),1))
