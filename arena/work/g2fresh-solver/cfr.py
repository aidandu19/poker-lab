"""Small vectorised CFR+ for two-player games with private hand classes.

Tree nodes are dicts. Decision: {'p': player, 'acts': [(label, child)]}
Terminal: {'term': 'fold', 'loser': p, 'tot': (t0, t1)} or {'term': 'sd', 'tot': (t0, t1)}
Payoffs are net chips for player 0; game is zero-sum.
"""
import numpy as np

SIZES = {  # raise fraction options (of pot after call) by raise depth on the street
    'pre': [[0.5, 1.0], [1.0], [1.0], [1.0], [1.0]],
    'post': [[0.5, 1.0], [1.0], [1.0], [1.0]],
}


def build(com, tot, stk, to_act, sizes, last_raise, label=''):
    """Single betting round, pot-limit, mirrors pokerlab.engine rules."""
    def rec(com, tot, stk, to_act, acted, nr, last_raise, hist):
        other = 1 - to_act
        to_call = com[other] - com[to_act]
        if acted[to_act] and to_call == 0:
            return {'term': 'sd', 'tot': tuple(tot), 'stk': tuple(stk), 'hist': hist}
        if stk[to_act] == 0:
            return {'term': 'sd', 'tot': tuple(tot), 'stk': tuple(stk), 'hist': hist}
        acts = []
        if to_call > 0:
            acts.append(('f', {'term': 'fold', 'loser': to_act, 'tot': tuple(tot), 'hist': hist + 'f'}))
        pay = min(to_call, stk[to_act])
        c2, t2, s2 = list(com), list(tot), list(stk)
        c2[to_act] += pay; t2[to_act] += pay; s2[to_act] -= pay
        a2 = list(acted); a2[to_act] = True
        acts.append(('c', rec(c2, t2, s2, other, a2, nr, last_raise, hist + 'c')))
        max_to = com[to_act] + stk[to_act]
        if stk[other] > 0 and max_to > com[other] and nr < len(sizes):
            min_to = min(com[other] + last_raise, max_to)
            max_to = min(max_to, com[other] + stk[other])
            pac = sum(tot) + to_call
            max_to = min(max_to, com[other] + pac)
            min_to = min(min_to, max_to)
            seen = set()
            for f in sizes[nr]:
                amt = int(max(min_to, min(com[other] + f * pac, max_to)))
                # snap to all-in if nearly all-in
                if amt > 0.8 * (com[to_act] + stk[to_act]) and max_to == com[to_act] + stk[to_act]:
                    amt = max_to
                if amt in seen:
                    continue
                seen.add(amt)
                p_ = amt - com[to_act]
                rs = amt - com[other]
                lr = max(last_raise, rs)
                c3, t3, s3 = list(com), list(tot), list(stk)
                c3[to_act] = amt; t3[to_act] += p_; s3[to_act] -= p_
                a3 = [False, False]; a3[to_act] = True
                acts.append(('r%d' % amt, rec(c3, t3, s3, other, a3, nr + 1, lr, hist + 'r%d,' % amt)))
        return {'p': to_act, 'acts': acts, 'hist': hist,
                'com': tuple(com), 'tot': tuple(tot), 'stk': tuple(stk)}
    return rec(list(com), list(tot), list(stk), to_act, [False, False], 0, last_raise, label)


def nodes(node, out=None):
    if out is None:
        out = []
    if 'p' in node:
        out.append(node)
        for _, ch in node['acts']:
            nodes(ch, out)
    return out


class Solver:
    eps = 0.0

    def __init__(self, root, W, share_fn, n0, n1):
        """W: joint weights [n0, n1]. share_fn(term_node) -> matrix P(player0 wins) [n0,n1]."""
        self.root = root
        self.W = W
        self.n = (n0, n1)
        self.dec = nodes(root)
        for k, nd in enumerate(self.dec):
            A = len(nd['acts'])
            nd['R'] = np.zeros((self.n[nd['p']], A))
            nd['S'] = np.zeros((self.n[nd['p']], A))
        self._prep(root, share_fn)

    def _prep(self, node, share_fn):
        if 'p' in node:
            for _, ch in node['acts']:
                self._prep(ch, share_fn)
            return
        t0, t1 = node['tot']
        if node['term'] == 'fold':
            u = -t0 if node['loser'] == 0 else t1
            node['M'] = self.W * u
        else:
            S = share_fn(node)
            node['M'] = self.W * (S * (t0 + t1) - t0)

    @staticmethod
    def strat(R):
        pos = np.maximum(R, 0)
        s = pos.sum(1, keepdims=True)
        A = R.shape[1]
        return np.where(s > 0, pos / np.where(s > 0, s, 1), 1.0 / A)

    def _cfr(self, node, r, it):
        if 'M' in node:
            M = node['M']
            return M @ r[1], -(M.T @ r[0])
        p = node['p']
        st0 = self.strat(node['R'])
        A = st0.shape[1]
        st = (1 - self.eps) * st0 + self.eps / A
        vp_a = []
        vo = 0
        for a, (_, ch) in enumerate(node['acts']):
            r2 = list(r)
            r2[p] = r[p] * st[:, a]
            v = self._cfr(ch, r2, it)
            vp_a.append(v[p])
            vo = vo + v[1 - p]
        vp_a = np.stack(vp_a, 1)
        vp = (vp_a * st).sum(1)
        node['R'] = np.maximum(node['R'] + vp_a - vp[:, None], 0)
        node['S'] += (it * r[p])[:, None] * st0
        out = [None, None]
        out[p] = vp
        out[1 - p] = vo
        return out

    def run(self, iters, r0=None, r1=None):
        r0 = np.ones(self.n[0]) if r0 is None else r0
        r1 = np.ones(self.n[1]) if r1 is None else r1
        self.r = (r0, r1)
        for it in range(1, iters + 1):
            self._cfr(self.root, [r0, r1], it)

    def avg(self, node):
        S = node['S']
        s = S.sum(1, keepdims=True)
        A = S.shape[1]
        return np.where(s > 0, S / np.where(s > 0, s, 1), 1.0 / A)

    def _br(self, node, r, brp):
        """Value vectors where brp best-responds to the others' average strategy."""
        if 'M' in node:
            M = node['M']
            return M @ r[1] if brp == 0 else -(M.T @ r[0])
        p = node['p']
        if p == brp:
            vs = [self._br(ch, r, brp) for _, ch in node['acts']]
            return np.max(np.stack(vs, 1), 1)
        st = self.avg(node)
        tot = 0
        for a, (_, ch) in enumerate(node['acts']):
            r2 = list(r)
            r2[p] = r[p] * st[:, a]
            tot = tot + self._br(ch, r2, brp)
        return tot

    def exploit(self):
        r0, r1 = self.r
        v0 = self._br(self.root, [r0, r1], 0) @ r0
        v1 = self._br(self.root, [r0, r1], 1) @ r1
        norm = self.W.sum() if self.W.ndim == 2 else 1
        return v0 / norm, v1 / norm
