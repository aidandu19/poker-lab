"""Restricted Nash response (Johanson et al. 2007) on the per-street toy game.

The opponent is, with probability PFIX, a fixed 'field' model (equity-vs-random threshold
player, the style the field's bots share) and otherwise a free CFR player. Implemented by
doubling the opponent's private types: rows 0..N-1 play the model, rows N..2N-1 are free.
We solve once with the OOP player restricted (keep the IP tables) and once with IP restricted
(keep the OOP tables)."""
import sys, json, time
import numpy as np
sys.path.insert(0, '/home/claude/poker-lab/arena/work/g2fresh-solver')
from cfr import build, Solver, SIZES

WD = '/home/claude/poker-lab/arena/work/g2fresh-solver/'
B = json.load(open(WD + 'buckets.json'))
ITERS = 2000
PFIX = 0.5
if __name__ == '__main__':
    ITERS = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    PFIX = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
EPS = 0.01
SPRS = [0.6, 1.2, 2.5, 5.0, 10.0]
P = 1000
N = 16
# field model parameters (averaged over the style bots' published numbers)
CM, RAISE_T, VALUE_T, BLUFF, BLUFF_R, RESPECT = -0.02, 0.82, 0.63, 0.33, 0.07, 0.05


def model_strategy(nd, eqb):
    p = nd['p']
    com, tot = nd['com'], nd['tot']
    to_call = com[1 - p] - com[p]
    pot = sum(tot)
    labels = [a for a, _ in nd['acts']]
    nraise = nd['hist'].count('r')
    raises = [i for i, a in enumerate(labels) if a[0] == 'r']
    S = np.zeros((N, len(labels)))
    for b in range(N):
        eq = eqb[b] - RESPECT * nraise
        if to_call > 0:
            po = to_call / (pot + to_call)
            if eq > RAISE_T and raises:
                S[b, raises[0]] = 1
            elif eq > po + CM:
                S[b, labels.index('c')] = 1
            else:
                if raises:
                    S[b, raises[0]] = BLUFF_R
                S[b, labels.index('f')] = 1 - S[b].sum()
        else:
            if raises:
                big = raises[-1] if len(raises) > 1 else raises[0]
                small = raises[0]
                if eq > VALUE_T:
                    S[b, small] = 0.5; S[b, big] = 0.5
                else:
                    S[b, small] = BLUFF
            S[b, labels.index('c')] = 1 - S[b].sum()
    return S


class RNR(Solver):
    def __init__(self, root, M, restricted, eqb):
        self.rp = restricted
        n = [N, N]
        n[restricted] = 2 * N
        W = np.ones((N, N)) / N
        Wt = np.concatenate([PFIX * W, (1 - PFIX) * W], 1)
        Mt = np.concatenate([M, M], 1)
        if restricted == 0:
            Wt, Mt = Wt.T.copy(), np.concatenate([M, M], 0)
        Solver.__init__(self, root, Wt, lambda nd: Mt, n[0], n[1])
        for nd in self.dec:
            if nd['p'] == restricted:
                nd['fix'] = model_strategy(nd, eqb)

    @staticmethod
    def strat(R):
        return Solver.strat(R)

    def _cfr(self, node, r, it):
        if 'fix' in node:
            # model rows: overwrite their regrets so regret-matching reproduces the model
            node['R'][:N] = node['fix']
        return Solver._cfr(self, node, r, it)


if __name__ == '__main__':
    out = {}
    t = time.time()
    for st in ('1', '2', '3'):
        M = np.array(B[st]['M'])
        q = np.array(B[st]['q'])
        eqb = np.interp((np.arange(N) + 0.5) / N, np.linspace(0, 1, len(q)), q)
        for spr in SPRS:
            stack = int(spr * P)
            for restricted in (1, 0):
                me = 1 - restricted
                root = build([0, 0], [P // 2, P // 2], [stack, stack], 1, SIZES['post'], 100)
                s = RNR(root, M, restricted, eqb)
                s.eps = EPS
                s.run(ITERS)
                tab = {}
                for nd in s.dec:
                    if nd['p'] != me:
                        continue
                    com, tot, p = nd['com'], nd['tot'], nd['p']
                    pac = sum(tot) + (com[1 - p] - com[p])
                    acts = []
                    for a, _ in nd['acts']:
                        if a[0] == 'r':
                            acts.append([a + ',', round((int(a[1:]) - com[1 - p]) / pac, 3)])
                        else:
                            acts.append([a, 0])
                    tab[nd['hist']] = {'p': p, 'acts': acts, 'probs': s.avg(nd).tolist()}
                out.setdefault('%s_%s' % (st, spr), {}).update(tab)
                if '' in tab:
                    print(st, spr, 'me OOP root', [a for a, _ in tab['']['acts']],
                          np.round(np.array(tab['']['probs']).mean(0), 2), flush=True)
    json.dump(out, open(WD + 'post_rnr_%s.json' % PFIX, 'w'))
    print('time', time.time() - t)
