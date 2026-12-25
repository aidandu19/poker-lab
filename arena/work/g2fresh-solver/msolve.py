"""Multi-street postflop toy game: 16 buckets per street, bucket transitions between
streets (imperfect recall: a player's infoset is betting history + current bucket),
pot-limit betting, one bet size + pot raises. Solved with vectorised CFR+."""
import sys, json, time
import numpy as np
sys.path.insert(0, '/home/claude/poker-lab/arena/work/g2fresh-solver')
from cfr import build, Solver

WD = '/home/claude/poker-lab/arena/work/g2fresh-solver/'
B = json.load(open(WD + 'buckets.json'))
TR = json.load(open(WD + 'trans.json'))
MS = {s: np.array(B[str(s)]['M']) for s in (1, 2, 3)}
TS = {1: np.array(TR['ft']), 2: np.array(TR['tr'])}
N = 16
SIZES = [[0.5, 1.0], [1.0], [1.0]]
P = 1000


def extend(node, street):
    """Replace non-final showdown terminals with a transition to the next street."""
    if 'p' in node:
        node['street'] = street
        for i, (a, ch) in enumerate(node['acts']):
            node['acts'][i] = (a, extend(ch, street))
        return node
    if node['term'] == 'fold':
        return node
    node['street'] = street
    if street == 3 or min(node['stk']) == 0:
        return node
    t0, t1 = node['tot']
    nxt = build([0, 0], [t0, t1], list(node['stk']), 1, SIZES, 100, node['hist'] + '|')
    return {'trans': TS[street], 'child': extend(nxt, street + 1), 'hist': node['hist']}


class MSolver(Solver):
    def _walk_dec(self, node, out):
        if 'trans' in node:
            self._walk_dec(node['child'], out)
        elif 'p' in node:
            out.append(node)
            for _, ch in node['acts']:
                self._walk_dec(ch, out)
        return out

    def __init__(self, root):
        self.root = root
        self.W = np.ones((N, N)) / N
        self.n = (N, N)
        self.dec = self._walk_dec(root, [])
        for nd in self.dec:
            A = len(nd['acts'])
            nd['R'] = np.zeros((N, A))
            nd['S'] = np.zeros((N, A))
        self._prep2(root)

    def _prep2(self, node):
        if 'trans' in node:
            return self._prep2(node['child'])
        if 'p' in node:
            for _, ch in node['acts']:
                self._prep2(ch)
            return
        t0, t1 = node['tot']
        if node['term'] == 'fold':
            node['M'] = self.W * (-t0 if node['loser'] == 0 else t1)
        else:
            node['M'] = self.W * (MS[node['street']] * (t0 + t1) - t0)

    def _cfr(self, node, r, it):
        if 'trans' in node:
            T = node['trans']
            v = self._cfr(node['child'], [r[0] @ T, r[1] @ T], it)
            return [T @ v[0], T @ v[1]]
        return Solver._cfr(self, node, r, it)

    def _br(self, node, r, brp):
        if 'trans' in node:
            T = node['trans']
            return T @ self._br(node['child'], [r[0] @ T, r[1] @ T], brp)
        return Solver._br(self, node, r, brp)


def solve(street, spr, iters, eps):
    stack = int(spr * P)
    root = build([0, 0], [P // 2, P // 2], [stack, stack], 1, SIZES, 100)
    root = extend(root, street)
    s = MSolver(root)
    s.eps = eps
    s.run(iters)
    ex = s.exploit()
    tab = {}
    for nd in s.dec:
        com, tot, p = nd['com'], nd['tot'], nd['p']
        pac = sum(tot) + (com[1 - p] - com[p])
        acts = []
        for a, _ in nd['acts']:
            if a[0] == 'r':
                acts.append([a + ',', round((int(a[1:]) - com[1 - p]) / pac, 3)])
            else:
                acts.append([a, 0])
        tab[nd['hist']] = {'p': p, 'acts': acts, 'probs': s.avg(nd).tolist()}
    return tab, (ex[0] + ex[1]) / P, len(s.dec)


if __name__ == '__main__':
    iters = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    eps = float(sys.argv[2]) if len(sys.argv) > 2 else 0.01
    plan = [(1, s) for s in (0.6, 1.2, 2.5, 5.0, 10.0)] + [(2, s) for s in (0.6, 1.2, 2.5, 5.0, 10.0)]
    out = {}
    for st, spr in plan:
        t = time.time()
        tab, ex, nn = solve(st, spr, iters, eps)
        out['%d_%s' % (st, spr)] = tab
        root = np.array(tab['']['probs'])
        print(st, spr, 'nodes', nn, 'exploit %.4f pots' % ex, 'time %.1f' % (time.time() - t),
              'root', [a for a, _ in tab['']['acts']], np.round(root.mean(0), 2), flush=True)
    json.dump(out, open(WD + 'multi.json', 'w'))
