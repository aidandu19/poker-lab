import sys
sys.path.insert(0, "/home/claude/poker-lab")
import importlib.util
from pokerlab.lab.baselines import make_baseline
from pokerlab.engine import play_hand
from pokerlab.lab.variants import ANTE_UP
from pokerlab.cards import card_str
import numpy as np
spec = importlib.util.spec_from_file_location("b", sys.argv[1]); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
opp = sys.argv[2]; n = int(sys.argv[3]); thr = float(sys.argv[4])
rng = np.random.default_rng(5)
me1, me2 = mod.Bot(), mod.Bot(); o1, o2 = make_baseline(opp, 3), make_baseline(opp, 4)
cnt=0
for i in range(n):
    d = rng.permutation(52)[:9]
    r1 = play_hand([me1, o1], d, hand_id=2*i, rules=ANTE_UP, record_notes=False); me1.hand_over(r1, 0)
    r2 = play_hand([o2, me2], d, hand_id=2*i+1, rules=ANTE_UP, record_notes=False); me2.hand_over(r2, 1)
    for r, s in ((r1,0),(r2,1)):
        if r.payoff[s] <= -thr*100 and i > n//2 and cnt < 14:
            cnt+=1
            acts = " ".join(("ME" if a["seat"]==s else "op")+":"+a["kind"]+("%d"%a["amount"] if a["kind"] in("bet","raise","call") else "") if "seat" in a else "|" for a in r.actions if a["kind"] not in ("post","ante"))
            print("seat",s, "me", " ".join(map(card_str,r.holes[s])), "op", " ".join(map(card_str,r.holes[1-s])), "board", " ".join(map(card_str,r.board)), r.payoff[s]/100, r.hand_names)
            print("   ", acts)
