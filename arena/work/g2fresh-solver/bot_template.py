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
MULTI_TABLE = None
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


PRE = _decode(PRE_TABLE)
POST = {k: _decode(v) for k, v in POST_TABLE.items()}
MULTI = {k: _decode(v) for k, v in MULTI_TABLE.items()}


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

    # ---- walk a table along this street's history -------------------------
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

    def _walk_multi(self, table, view, first, pot):
        """Walk the multi-street table from the start of street `first`."""
        hist = ''
        for s in range(first, view.street + 1):
            if s > first:
                hist += '|'
            com = [0, 0]
            for (st, seat, kind, amt) in view.history:
                if st != s:
                    continue
                node = table.get(hist)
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
                    f = (amt - com[1 - seat]) / max(pac, 1)
                    i = _nearest_raise(acts, f)
                    if i is None:
                        return None
                    pot += amt - com[seat]
                    com[seat] = amt
                    hist += acts[i][0]
                else:
                    return None
        node = table.get(hist)
        if node is None or node[0] != view.seat:
            return None
        return node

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
        node, _ = self._walk(PRE, view, (50, 100), view.rules.ante * 2 + 150)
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
        raw_bucket = min(int(pct * NB), NB - 1)
        # chips each seat put in on each postflop street so far
        put = {}
        for (s_, seat, kind, amt) in view.history:
            if s_ >= 1 and kind in ('call', 'bet', 'raise'):
                c = put.setdefault(s_, [0, 0])
                if kind == 'call':
                    c[seat] = c[1 - seat]
                else:
                    c[seat] = amt
        for first in (1, 2):
            if first > st or first > 2:
                continue
            later = [put.get(k, [0, 0]) for k in range(first, 4)]
            pot_f = view.pot - sum(c[0] + c[1] for c in later)
            stk_f = min(view.stacks[i] + sum(c[i] for c in later) for i in (0, 1))
            spr_f = stk_f / max(pot_f, 1)
            sk = min(SPRS, key=lambda v: abs(math.log(v) - math.log(max(spr_f, 0.05))))
            table = MULTI.get('%d_%s' % (first, sk))
            node = self._walk_multi(table, view, first, pot_f) if table else None
            if node is not None:
                p, acts, rows = node
                return self._choose(view, acts, rows[raw_bucket])
        opp_aggr = sum(1 for (s, seat, k, _) in view.history
                       if 0 < s < st and seat != view.seat and k in ('bet', 'raise'))
        pct = min(max(pct - OPP_SHIFT * opp_aggr, 0.0), 0.999)
        bucket = int(pct * NB)
        pot0 = view.pot - view.committed[0] - view.committed[1]
        stack0 = min(view.stacks[0] + view.committed[0], view.stacks[1] + view.committed[1])
        spr = stack0 / max(pot0, 1)
        sk = min(SPRS, key=lambda s: abs(math.log(s) - math.log(max(spr, 0.05))))
        table = POST.get('%d_%s' % (st, sk))
        node, _ = self._walk(table, view, (0, 0), pot0)
        if node is not None:
            p, acts, rows = node
            return self._choose(view, acts, rows[bucket])
        if view.to_call == 0:
            return Action('c')
        return Action('c') if x - 0.05 * opp_aggr > view.pot_odds() + 0.05 else Action('f')
