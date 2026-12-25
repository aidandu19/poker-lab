"""g2fresh-solver: tables from a small CFR+ solver for Ante Up (30bb, 0.5bb ante, pot-limit).

Preflop: 169-class CFR+ solve of the pot-limit preflop tree; flop values = equity with a
position realisation bonus. Postflop: per street and SPR, a one-street pot-limit toy game
over 16 strength buckets (percentile of equity vs random), with a bucket-vs-bucket showdown
matrix measured offline. Off-tree spots fall back to simple pot-odds rules.
"""
import math
import random

import numpy as np

from pokerlab.cards import equity_vs_random, river_strength, hand_class
from pokerlab.engine import Action

PRE_TABLE = None
POST_TABLE = None
LINES_TABLE = None
QUANTILES = None

NB = 16
SPRS = [0.6, 1.2, 2.5, 5.0, 10.0]
OPP_SHIFT = 0.07
SAMPLES = 200


def _decode(table):
    out = {}
    for k, (p, acts, enc) in table.items():
        A = len(acts)
        rows = [[ord(c) - 48 for c in enc[i:i + A]] for i in range(0, len(enc), A)]
        out[k] = (p, acts, rows)
    return out


PRE_BY = {m: _decode(v) for m, v in PRE_TABLE.items()}
PRE = PRE_BY['avg']
POST = {k: _decode(v) for k, v in POST_TABLE.items()}
LINES = {m: {k: _decode(v) for k, v in tabs.items()} for m, tabs in LINES_TABLE.items()}
LINE_GRID = {}
for _k in LINES['avg']:
    _c, _s, _r = _k.split('_')
    LINE_GRID.setdefault((_c, int(_s)), []).append(float(_r))
LINE_CAT = {'cc': 'L', 'r250,c': 'S2', 'r400,c': 'S4', 'cr250,c': 'I', 'cr400,c': 'I',
            'r250,r850,c': 'T', 'r400,r1300,c': 'T', 'cr250,r850,c': 'T', 'cr400,r1300,c': 'T'}


def _pct(street, x):
    q = QUANTILES[street]
    return float(np.interp(x, q, np.linspace(0.0, 1.0, len(q))))


def _nearest_raise(acts, f):
    best, bd = None, 1e9
    for i, (lab, fr) in enumerate(acts):
        if lab[0] == 'r':
            d = abs(math.log(max(f, 0.05)) - math.log(max(fr, 0.05)))
            if d < bd:
                best, bd = i, d
    return best


class Bot:
    name = "g2fresh-solver"

    def __init__(self):
        self.rng = random.Random(20261225)
        # opponent's postflop tendencies, used only to pick which solved table set to play
        self.agg = [0, 0]               # aggressive, passive (check/call) actions
        self.fb = [0, 0]                # folds when facing a bet, times facing a bet
        self.sbf = [0, 0, 0]            # opponent as small blind, first action: raise, limp, fold
        self.sizes = []                 # opponent's postflop opening bet sizes (pot fractions)
        self.model = 'avg'

    def hand_over(self, record, seat):
        opp = 1 - seat
        com = [0, 0]
        first = True
        for a in record.actions:
            if first and 'seat' in a and a.get('kind') not in ('post', 'ante'):
                first = False
                if a['seat'] == opp == 0:
                    k = {'raise': 0, 'call': 1, 'fold': 2}.get(a['kind'])
                    if k is not None:
                        self.sbf[k] += 1
            if a.get('kind') == 'deal':
                com = [0, 0]
                continue
            if 'seat' not in a or a.get('kind') in ('post', 'ante'):
                continue
            s = a['seat']
            if a.get('street', 0) > 0 and s == opp:
                facing = com[1 - s] > com[s]
                if facing:
                    self.fb[1] += 1
                    if a['kind'] == 'fold':
                        self.fb[0] += 1
                if a['kind'] == 'bet' and len(self.sizes) < 60:
                    before = a['pot'] - a['amount']
                    self.sizes.append(round(a['amount'] / max(before, 1) * 50))
                if a['kind'] in ('bet', 'raise'):
                    self.agg[0] += 1
                elif a['kind'] in ('check', 'call'):
                    self.agg[1] += 1
            if a['kind'] in ('bet', 'raise'):
                com[s] = a['amount']
            elif a['kind'] == 'call':
                com[s] = com[1 - s]
        m = sum(self.agg)
        nsb = sum(self.sbf)
        if m >= 20 and self.fb[1] >= 8:
            agg = self.agg[0] / m
            fold = self.fb[0] / self.fb[1]
            a_thr, p_thr = (0.57, 0.25) if seat == 0 else (0.65, 0.18)
            if len(self.sizes) >= 20 and len(set(self.sizes)) >= 0.3 * len(self.sizes):
                self.model = 'random'
            elif agg >= a_thr or (nsb >= 10 and self.sbf[0] > 0.75 * nsb):
                self.model = 'aggro'
            elif (agg < p_thr and fold < 0.4) or (nsb >= 10 and self.sbf[1] > 0.3 * nsb):
                self.model = 'passive'
            else:
                self.model = 'tight'

    def _walk(self, table, view, com, pot):
        """Return (node, hist) or (None, None) if the line left the tree."""
        hist = ''
        com = list(com)
        for (st, seat, kind, amt) in view.history:
            if st != view.street:
                continue
            node = table.get(hist)
            if node is None:
                return None, None
            p, acts, _ = node
            if kind in ('check', 'call'):
                pay = com[1 - seat] - com[seat]
                com[seat] += pay
                pot += pay
                hist += 'c'
            elif kind in ('bet', 'raise'):
                pac = pot + (com[1 - seat] - com[seat])
                f = (amt - com[1 - seat]) / max(pac, 1)
                i = _nearest_raise(acts, f)
                if i is None:
                    return None, None
                pot += amt - com[seat]
                com[seat] = amt
                hist += acts[i][0]
            else:
                return None, None
        node = table.get(hist)
        if node is None or node[0] != view.seat:
            return None, None
        return node, hist

    def _pre_line(self, view):
        """Map the whole preflop action sequence onto the preflop tree."""
        hist = ''
        com = [50, 100]
        pot = view.rules.ante * 2 + 150
        for (st, seat, kind, amt) in view.history:
            if st != 0:
                break
            node = PRE.get(hist)
            if node is None:
                return None
            p, acts, _ = node
            if kind in ('check', 'call'):
                pay = com[1 - seat] - com[seat]
                com[seat] += pay
                pot += pay
                hist += 'c'
            elif kind in ('bet', 'raise'):
                pac = pot + (com[1 - seat] - com[seat])
                i = _nearest_raise(acts, (amt - com[1 - seat]) / max(pac, 1))
                if i is None:
                    return None
                pot += amt - com[seat]
                com[seat] = amt
                hist += acts[i][0]
            else:
                return None
        return hist

    def _choose(self, view, acts, probs):
        r = self.rng.random() * max(sum(probs), 1)
        k = len(probs) - 1
        acc = 0
        for i, pr in enumerate(probs):
            acc += pr
            if r < acc:
                k = i
                break
        lab, fr = acts[k]
        if lab == 'f':
            return Action('f') if view.to_call > 0 else Action('c')
        if lab == 'c':
            return Action('c')
        if not view.can_raise:
            return Action('c')
        opp = view.committed[1 - view.seat]
        target = opp + fr * (view.pot + view.to_call)
        return Action('r', int(min(max(target, view.min_raise_to), view.max_raise_to)))

    # ---- decisions ---------------------------------------------------------
    def act(self, view):
        if view.street == 0:
            return self._preflop(view)
        return self._postflop(view)

    def _preflop(self, view):
        cls = hand_class(view.hole[0], view.hole[1])
        node, _ = self._walk(PRE_BY.get('eq' if self.model == 'random' else self.model, PRE), view, (50, 100), view.rules.ante * 2 + 150)
        if node is not None:
            p, acts, rows = node
            return self._choose(view, acts, rows[cls])
        # off-tree: equity vs random against price, tightened by the raise size
        eq = equity_vs_random(view.hole[0], view.hole[1], np.zeros(0, dtype=np.int64), 150)
        if view.to_call == 0:
            return Action('c')
        return Action('c') if eq - 0.08 > view.pot_odds() else Action('f')

    def _postflop(self, view):
        st = view.street
        b = np.array(view.board, dtype=np.int64)
        if st == 3:
            x = river_strength(view.hole[0], view.hole[1], b)
        else:
            x = equity_vs_random(view.hole[0], view.hole[1], b, SAMPLES)
        pct = _pct(st, x)
        opp_aggr = sum(1 for (s, seat, k, _) in view.history
                       if 0 < s < st and seat != view.seat and k in ('bet', 'raise'))
        pct = min(max(pct - OPP_SHIFT * opp_aggr, 0.0), 0.999)
        bucket = int(pct * NB)
        pot0 = view.pot - view.committed[0] - view.committed[1]
        stack0 = min(view.stacks[0] + view.committed[0], view.stacks[1] + view.committed[1])
        spr = stack0 / max(pot0, 1)
        cat = LINE_CAT.get(self._pre_line(view))
        if cat is not None and (cat, st) in LINE_GRID:
            sk = min(LINE_GRID[(cat, st)], key=lambda s: abs(math.log(s) - math.log(max(spr, 0.05))))
            tabs = LINES.get('tight' if self.model == 'random' else self.model) or LINES['avg']
            table = tabs.get('%s_%d_%s' % (cat, st, sk))
            node, _ = self._walk(table, view, (0, 0), pot0)
            if node is not None:
                p, acts, rows = node
                return self._choose(view, acts, rows[bucket])
        sk = min(SPRS, key=lambda s: abs(math.log(s) - math.log(max(spr, 0.05))))
        table = POST.get('%d_%s' % (st, sk))
        node, _ = self._walk(table, view, (0, 0), pot0)
        if node is not None:
            p, acts, rows = node
            return self._choose(view, acts, rows[bucket])
        if view.to_call == 0:
            return Action('c')
        return Action('c') if x - 0.05 * opp_aggr > view.pot_odds() + 0.05 else Action('f')
