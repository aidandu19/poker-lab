"""Per preflop-line postflop tables: RNR toy games whose starting bucket distributions come
from the solved preflop ranges of that line (169-class reach x P(bucket | class))."""
import sys, json, time, re
import numpy as np
sys.path.insert(0, '/home/claude/poker-lab/arena/work/g2fresh-solver')
import solve_rnr as R
from cfr import build, SIZES
from pokerlab.cards import class_name

WD = '/home/claude/poker-lab/arena/work/g2fresh-solver/'
pre = json.load(open(WD + 'pre.json'))
C = np.array(json.load(open(WD + 'classbuckets.json'))['C'])
B = R.B
N = R.N
ITERS = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
R.PFIX = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
prior = np.array([6 if class_name(i)[0] == class_name(i)[1] and len(class_name(i)) == 2
                  else (4 if class_name(i).endswith('s') else 12) for i in range(169)], float)

CATS = {
    'L': ['cc'],
    'S2': ['r250,c'],
    'S4': ['r400,c'],
    'I': ['cr250,c', 'cr400,c'],
    'T': ['r250,r850,c', 'r400,r1300,c', 'cr250,r850,c', 'cr400,r1300,c'],
}
FLOP_SPR = {'L': [9.7], 'S2': [4.6], 'S4': [2.9], 'I': [2.9, 4.6], 'T': [0.63, 1.2]}
LATE_SPR = [0.6, 1.5, 4.0]
LATE_SPR_T = [0.4, 1.0]
MODELS = {  # CM, RAISE_T, VALUE_T, BLUFF, BLUFF_R, RESPECT
    'avg': (-0.02, 0.82, 0.63, 0.33, 0.07, 0.05),
    'tight': (0.05, 0.84, 0.65, 0.2, 0.03, 0.07),
    'aggro': (0.0, 0.74, 0.57, 0.55, 0.15, 0.03),
    'passive': (-0.12, 0.92, 0.75, 0.05, 0.0, 0.02),
}
MODEL = sys.argv[3] if len(sys.argv) > 3 else 'avg'
R.CM, R.RAISE_T, R.VALUE_T, R.BLUFF, R.BLUFF_R, R.RESPECT = MODELS[MODEL]


def line_reach(line):
    r = [prior.copy(), prior.copy()]
    hist = ''
    for tok in re.findall(r'c|r\d+,', line):
        nd = pre[hist]
        a = nd['acts'].index(tok.rstrip(','))
        r[nd['p']] = r[nd['p']] * (np.array(nd['probs'])[:, a] + 1e-3)
        hist += tok
    return r


def cat_reach(cat):
    tot = [np.zeros(169), np.zeros(169)]
    for ln in CATS[cat]:
        r = line_reach(ln)
        w = r[0].sum() * r[1].sum()          # how often the line happens (ignoring blockers)
        tot[0] += r[0] / r[0].sum() * w
        tot[1] += r[1] / r[1].sum() * w
    return [t / t.sum() for t in tot]


if __name__ == '__main__':
    out = {}
    t = time.time()
    for cat in CATS:
        rc = cat_reach(cat)
        for st in (1, 2, 3):
            M = np.array(B[str(st)]['M'])
            q = np.array(B[str(st)]['q'])
            eqb = np.interp((np.arange(N) + 0.5) / N, np.linspace(0, 1, len(q)), q)
            d = [rc[0] @ C[st - 1], rc[1] @ C[st - 1]]
            d = [x / x.sum() * N for x in d]
            grid = FLOP_SPR[cat] if st == 1 else (LATE_SPR_T if cat == 'T' else LATE_SPR)
            for spr in grid:
                stack = int(spr * R.P)
                for restricted in (1, 0):
                    me = 1 - restricted
                    root = build([0, 0], [R.P // 2, R.P // 2], [stack, stack], 1, SIZES['post'], 100)
                    s = R.RNR(root, M, restricted, eqb)
                    s.eps = R.EPS
                    r0 = d[0] if restricted != 0 else np.concatenate([d[0], d[0]])
                    r1 = d[1] if restricted != 1 else np.concatenate([d[1], d[1]])
                    s.run(ITERS, r0, r1)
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
                    out.setdefault('%s_%d_%s' % (cat, st, spr), {}).update(tab)
        print(cat, 'IP dist flop', np.round(d[0] if False else (rc[0] @ C[0]), 2)[-4:],
              'OOP', np.round(rc[1] @ C[0], 2)[-4:], 'time %.0f' % (time.time() - t), flush=True)
    json.dump(out, open(WD + 'lines_%s_%s.json' % (MODEL, R.PFIX), 'w'))
