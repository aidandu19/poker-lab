import sys, importlib.util, numpy as np
sys.path.insert(0,'/home/claude/poker-lab')
from pokerlab.engine import play_hand
from pokerlab.lab.variants import ANTE_UP
from pokerlab.lab.baselines import make_baseline, FIELD
spec=importlib.util.spec_from_file_location("b",sys.argv[1]); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
for opp in FIELD:
    rng=np.random.default_rng(3); A=m.Bot(); O=make_baseline(opp,1)
    for i in range(300):
        d=rng.permutation(52); play_hand([A,O] if i%2 else [O,A],d,rules=ANTE_UP,hand_id=i) if False else None
        if i%2: play_hand([A,O],d,rules=ANTE_UP,hand_id=i)
        else:
            A2=A; play_hand([O,A],d,rules=ANTE_UP,hand_id=i)
    print('%-8s'%opp, ' '.join('%s=%.2f'%(k,getattr(A,k).rate()) for k in ['open','limp','fvo','tb','iso','f3','fb4','ffb','agg']))
    if hasattr(A,'sd_pre'): print('   sdpre', A.sd_pre[1], A.sd_pre[0]/max(1,A.sd_pre[1]), 'sdpost', A.sd_post[1], A.sd_post[0]/max(1,A.sd_post[1]))
    if hasattr(A,'calib'): print('   calib', A.calib[1], A.calib[0]/(A.calib[1]+8))
