import sys, time, numpy as np
from pokerlab.cards import equity_vs_random, river_strength, eval_hand, hand_class
from pokerlab.agents.styles import preflop_percentile
N = int(sys.argv[1]); seed = int(sys.argv[2])
rng = np.random.default_rng(seed)
D = np.zeros((N, 9), np.int64)
E = np.zeros((N, 2, 3), np.float32)   # [deal, player(0=us,1=opp), street flop/turn/river]
SD = np.zeros(N, np.int8); CL = np.zeros((N, 2), np.int16); PCT = np.zeros((N, 2), np.float32)
t = time.time()
for i in range(N):
    d = rng.permutation(52)[:9]; D[i] = d
    b = d[4:9]
    for p in range(2):
        h0, h1 = int(d[2*p]), int(d[2*p+1])
        E[i, p, 0] = equity_vs_random(h0, h1, b[:3], 250)
        E[i, p, 1] = equity_vs_random(h0, h1, b[:4], 250)
        E[i, p, 2] = river_strength(h0, h1, b)
        CL[i, p] = hand_class(h0, h1); PCT[i, p] = preflop_percentile((h0, h1))
    s0 = eval_hand(int(d[0]), int(d[1]), b); s1 = eval_hand(int(d[2]), int(d[3]), b)
    SD[i] = 1 if s0 > s1 else (-1 if s0 < s1 else 0)
np.savez_compressed(f"deals_{seed}.npz", D=D, E=E, SD=SD, CL=CL, PCT=PCT)
print("done", N, time.time() - t)
