"""g1-shortstack v2: shallow-stack (30bb, ante, pot-limit) commitment bot.

Core ideas
- Antes make the pot 2.5bb before action: open wide from the button, defend wide.
- Pot-limit preflop: open = pot (4bb), 3-bet = pot (13bb), 4-bet = all in.
  After a 3-bet SPR is ~0.6, so a hand worth 3-betting/calling is committed.
- Postflop decisions keyed off stack-to-pot ratio (SPR). Equity is measured
  against the opponent's *estimated preflop range* (not a random hand): we
  count how often the opponent folds/calls/raises at each preflop spot and
  read their action as a slice of the percentile ranking.
- Low SPR + equity beats the all-in price -> get it in. Higher SPR -> bet pot
  with value so the money goes in by the river; bluff only vs folders.
"""
import random

import numpy as np

from pokerlab.cards import evaluate
from pokerlab.engine import Action
from pokerlab.lab.api import preflop_percentile

PCT = np.ones((52, 52))
for _a in range(52):
    for _b in range(52):
        if _a != _b:
            PCT[_a, _b] = preflop_percentile((_a, _b))
PCT_L = PCT.tolist()


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def connects(a, b, board):
    """Does the hole pair connect with the board: pair+, pocket pair or flush draw."""
    ra, rb = a >> 2, b >> 2
    if ra == rb:
        return True
    for c in board:
        r = c >> 2
        if r == ra or r == rb:
            return True
    scount = [0, 0, 0, 0]
    for c in board:
        scount[c & 3] += 1
    need = 5 if len(board) == 5 else 4
    sa, sb = a & 3, b & 3
    if sa == sb:
        return scount[sa] + 2 >= need
    return scount[sa] + 1 >= 5 or scount[sb] + 1 >= 5


# Prior action counts (fold, call, raise) per preflop node (seat, raises, facing)
PRIORS = {
    (0, 0, True): [1.0, 1.0, 3.0],    # SB first in
    (1, 0, False): [0.0, 3.5, 1.5],   # BB vs limp
    (1, 1, True): [2.0, 2.5, 0.5],    # BB vs open
    (0, 1, True): [2.0, 2.0, 1.0],    # SB vs iso
    (0, 2, True): [2.0, 1.0, 0.6],    # SB vs 3-bet
    (1, 2, True): [2.0, 1.0, 0.6],
}


class Bot:
    name = "g1-shortstack"

    def __init__(self):
        self.nodes = {k: list(v) for k, v in PRIORS.items()}
        self.opp_post_acts = 6.0
        self.opp_post_aggr = 2.0
        self.opp_faced_bet = 6.0
        self.opp_fold_bet = 2.4
        self.rng = random.Random(12345)
        self.sd_obs = [(0.5, 0.3)] * 4      # (base air prob, observed air) prior ~ bw 0.43
        self.bw_est = 0.43

    # ---------------------------------------------------------------- stats
    def _node(self, key):
        if key not in self.nodes:
            self.nodes[key] = [1.0, 1.0, 0.5]
        return self.nodes[key]

    def hand_over(self, record, seat):
        opp = 1 - seat
        raises = 0
        committed = [50, 100]
        facing = False
        for a in record.actions:
            s = a.get("seat")
            k = a.get("kind")
            st = a.get("street", 0)
            if k == "deal":
                facing = False
                continue
            if s is None or k in ("post", "ante"):
                continue
            if st == 0:
                fac = committed[1 - s] > committed[s]
                if s == opp:
                    key = (s, min(raises, 3), fac)
                    idx = 0 if k == "fold" else 2 if k == "raise" else 1
                    self._node(key)[idx] += 1
                if k == "raise":
                    raises += 1
                    committed[s] = a.get("amount", committed[s])
                elif k == "call":
                    committed[s] = committed[1 - s]
            else:
                if s == opp:
                    self.opp_post_acts += 1
                    if k in ("bet", "raise"):
                        self.opp_post_aggr += 1
                    if facing:
                        self.opp_faced_bet += 1
                        if k == "fold":
                            self.opp_fold_bet += 1
                    facing = False
                else:
                    facing = k in ("bet", "raise")
        self._record_showdown(record, opp)

    def _record_showdown(self, record, opp):
        hole = record.holes[opp] if record.holes else None
        if not record.showdown or hole is None or hole[0] is None:
            return
        a, b = int(hole[0]), int(hole[1])
        full = list(record.board)
        street = 0
        nb = [0, 3, 4, 5]
        for act in record.actions:
            if act.get("kind") == "deal":
                street = act.get("street", street)
                continue
            if street > 0 and act.get("seat") == opp and act.get("kind") in ("bet", "raise"):
                board = full[:nb[street]]
                used = set(board) | {a, b} | set(record.holes[1 - opp])
                deck = [c for c in range(52) if c not in used]
                # base rate of air among random combos (subsample for speed)
                tot = 0
                air = 0
                for i in range(0, len(deck), 2):
                    for j in range(i + 1, len(deck), 3):
                        tot += 1
                        if not connects(deck[i], deck[j], board):
                            air += 1
                q = air / max(tot, 1)
                y = 0.0 if connects(a, b, board) else 1.0
                self.sd_obs.append((q, y))
        if len(self.sd_obs) > 300:
            self.sd_obs = self.sd_obs[:4] + self.sd_obs[-296:]
        # solve for bw: sum of predicted air = sum of observed air
        obs = sum(y for _, y in self.sd_obs)
        lo, hi = 0.03, 2.0
        for _ in range(25):
            mid = 0.5 * (lo + hi)
            pred = sum(q * mid / (q * mid + 1 - q) for q, _ in self.sd_obs)
            if pred > obs:
                hi = mid
            else:
                lo = mid
        self.bw_est = 0.5 * (lo + hi)

    @property
    def aggr(self):
        return self.opp_post_aggr / self.opp_post_acts

    @property
    def fold_rate(self):
        return self.opp_fold_bet / self.opp_faced_bet

    def _freq(self, key):
        n = self._node(key)
        t = sum(n)
        return n[0] / t, n[1] / t, n[2] / t

    def opp_range(self, v):
        """Percentile interval [lo, hi] for opponent from preflop actions."""
        op = 1 - v.seat
        lo, hi = 0.0, 1.0
        raises = 0
        committed = [50, 100]
        for (st, s, k, amt) in v.history:
            if st != 0:
                break
            fac = committed[1 - s] > committed[s]
            if s == op:
                f, c, r = self._freq((s, min(raises, 3), fac))
                # within the current range [lo, hi], the action takes a slice
                width = hi - lo
                if k == "raise":
                    hi = lo + width * max(r, 0.03)
                elif k in ("call", "check"):
                    nlo = lo + width * r
                    nhi = lo + width * min(1.0, r + c) if fac else hi
                    lo, hi = nlo, max(nhi, nlo + 0.03)
            if k == "raise":
                raises += 1
                committed[s] = amt
            elif k == "call":
                committed[s] = committed[1 - s]
        return lo, hi

    # ---------------------------------------------------------------- equity
    def range_equity(self, v, samples=180, bluff_w=1.0):
        lo, hi = self.opp_range(v)
        h0, h1 = v.hole
        board = list(v.board)
        used = set(board)
        used.add(h0)
        used.add(h1)
        deck = [c for c in range(52) if c not in used]
        # enumerate opponent combos in range
        combos = []
        for i in range(len(deck)):
            a = deck[i]
            row = PCT_L[a]
            for j in range(i + 1, len(deck)):
                b = deck[j]
                p = row[b]
                if lo - 0.02 <= p <= hi + 0.02:
                    combos.append((a, b))
        if len(combos) < 10:
            combos = [(deck[i], deck[j]) for i in range(len(deck)) for j in range(i + 1, len(deck))]
        cum = None
        if bluff_w < 1.0 and board:
            # condition on the opponent's betting: hands that connect with the
            # board (pair+, pocket pair, flush draw) keep weight 1, air gets bluff_w
            branks = set(c >> 2 for c in board)
            scount = [0, 0, 0, 0]
            for c in board:
                scount[c & 3] += 1
            river = len(board) == 5
            cum = []
            acc = 0.0
            for a, b in combos:
                ra, rb = a >> 2, b >> 2
                strong = ra == rb or ra in branks or rb in branks
                if not strong:
                    sa, sb = a & 3, b & 3
                    if sa == sb:
                        strong = scount[sa] + 2 >= (5 if river else 4)
                    else:
                        strong = scount[sa] + 1 >= 5 or scount[sb] + 1 >= 5
                acc += 1.0 if strong else bluff_w
                cum.append(acc)
        need = 5 - len(board)
        rng = self.rng
        me_buf = np.empty(7, np.int64)
        op_buf = np.empty(7, np.int64)
        nb = len(board)
        for i, c in enumerate(board):
            me_buf[2 + i] = c
            op_buf[2 + i] = c
        me_buf[0], me_buf[1] = h0, h1
        tot = 0.0
        if need == 0:
            me_s = evaluate(me_buf)
            n = min(samples, len(combos))
            if cum is not None:
                pick = rng.choices(combos, cum_weights=cum, k=samples)
                n = samples
            else:
                pick = combos if len(combos) <= samples else rng.sample(combos, samples)
            for a, b in pick:
                op_buf[0], op_buf[1] = a, b
                o = evaluate(op_buf)
                tot += 1.0 if me_s > o else 0.5 if me_s == o else 0.0
            return tot / n
        picks = rng.choices(combos, cum_weights=cum, k=samples) if cum is not None else None
        for t in range(samples):
            a, b = picks[t] if picks is not None else combos[rng.randrange(len(combos))]
            # draw runout avoiding a, b
            run = []
            while len(run) < need:
                c = deck[rng.randrange(len(deck))]
                if c != a and c != b and c not in run:
                    run.append(c)
            for i, c in enumerate(run):
                me_buf[2 + nb + i] = c
                op_buf[2 + nb + i] = c
            op_buf[0], op_buf[1] = a, b
            m = evaluate(me_buf)
            o = evaluate(op_buf)
            tot += 1.0 if m > o else 0.5 if m == o else 0.0
        return tot / samples

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _raise(view, to):
        to = int(clamp(to, view.min_raise_to, view.max_raise_to))
        return Action("r", to)

    @staticmethod
    def _pot_raise(view, frac=1.0):
        opp = view.committed[1 - view.seat]
        return Bot._raise(view, opp + frac * (view.pot + view.to_call))

    def act(self, view):
        if view.street == 0:
            return self._preflop(view)
        return self._postflop(view)

    # ---------------------------------------------------------------- preflop
    def _preflop(self, v):
        p = PCT_L[v.hole[0]][v.hole[1]]           # 0 best .. 1 worst
        me, op = v.seat, 1 - v.seat
        opp_c = v.committed[op]
        raises = sum(1 for h in v.history if h[2] == "raise")
        eff = min(v.stacks[0] + v.committed[0], v.stacks[1] + v.committed[1])

        if me == 0 and not v.history:
            # antes pay for steals: open wider the more the big blind folds
            f_bb = self._freq((1, 1, True))[0]
            open_thr = clamp(0.78 + 0.8 * (f_bb - 0.3), 0.68, 1.0)
            if p < open_thr and v.can_raise:
                return self._pot_raise(v)
            # completing only pays if the big blind lets us see flops
            iso_r = self._freq((1, 0, False))[2]
            if iso_r > 0.5:
                return Action("f")
            return Action("c")

        if v.to_call == 0:
            # isolate a limp with hands ahead of the limping range
            lo, hi = self.opp_range(v)
            iso = clamp(0.5 * (lo + hi), 0.30, 0.55)
            if p < iso and v.can_raise:
                return self._pot_raise(v)
            return Action("c")

        # opponent's range for their last raise
        lo, hi = self.opp_range(v)
        po = v.pot_odds()

        if raises == 1:
            # 3-bet value: top part of their range or tighter
            three = clamp(0.35 * hi, 0.06, 0.20)
            if p < three and v.can_raise:
                return self._pot_raise(v)
            size_bb = opp_c / 100.0
            defend = 0.80 if size_bb <= 2.6 else 0.70 if size_bb <= 4.1 else 0.45
            defend += 0.15 * clamp(hi - 0.5, 0.0, 0.5)
            if me == 0:
                defend = clamp(0.35 + 0.4 * hi, 0.35, 0.7)
            # pot 3-bet as a steal when the raiser over-folds to re-raises:
            # risk ~7.5bb to win ~4.5bb of dead money, break-even ~62% folds
            f3 = self._freq((op, 2, True))[0]
            if v.can_raise and f3 > 0.62 and p >= defend:
                if self.rng.random() < clamp((f3 - 0.62) / 0.2, 0.0, 1.0):
                    return self._pot_raise(v)
            return Action("c") if p < defend else Action("f")

        # Facing a 3-bet or more: tiny SPR, stack-off decision with range equity
        eq = self.range_equity(v, samples=150)
        commit = (opp_c / max(eff, 1)) > 0.6 or not v.can_raise
        if not commit and eq > 0.55:
            return self._raise(v, v.max_raise_to)
        # we will be committed: compare equity to all-in price
        risk = eff - (v.committed[me])
        pot_final = 2 * eff + 100             # both stacks + antes
        need = risk / pot_final
        return Action("c") if eq > need - 0.02 else Action("f")

    # ---------------------------------------------------------------- postflop
    def _postflop(self, v):
        me, op = v.seat, 1 - v.seat
        opp_bets_hand = sum(1 for h in v.history if h[1] == op and h[2] in ("bet", "raise") and h[0] > 0)
        opp_bets_street = sum(1 for h in v.history if h[1] == op and h[2] in ("bet", "raise")
                              and h[0] == v.street)
        bw = 1.0
        if opp_bets_hand:
            # air share in a betting range rises with the opponent's aggression
            bw = clamp(self.bw_est, 0.05, 1.0)
        eq = self.range_equity(v, samples=130, bluff_w=bw)
        behind = min(v.stacks[0], v.stacks[1])
        spr = behind / max(v.pot, 1)
        adj = eq - 0.02 * opp_bets_street
        pf_raises = [h for h in v.history if h[0] == 0 and h[2] == "raise"]
        was_pfr = bool(pf_raises) and pf_raises[-1][1] == me
        r = self.rng.random()

        if v.to_call == 0:
            if spr <= 1.3 and adj > 0.50 and v.can_raise:
                return self._pot_raise(v, 1.0)
            fr = self.fold_rate
            value_thr = clamp(0.52 + 0.25 * fr, 0.54, 0.68)
            if adj > value_thr and v.can_raise:
                # geometric sizing: equal pot fractions that get the stacks in by the river
                streets_left = 4 - v.street
                geo = ((1 + 2 * spr) ** (1.0 / streets_left) - 1) / 2
                if adj > 0.75:
                    frac = 1.0 if fr < 0.35 else clamp(geo, 0.6, 1.0)
                else:
                    frac = clamp(geo, 0.45, 0.8)
                return self._pot_raise(v, frac)
            fr = self.fold_rate
            bluff_freq = clamp((fr - 0.25) * 1.6, 0.0, 0.8)
            if v.street == 1 and was_pfr:
                bluff_freq = clamp(bluff_freq + 0.15, 0.0, 0.85)
            elif v.street == 3:
                bluff_freq *= 0.6
            if v.can_raise and adj < 0.45 and r < bluff_freq and fr > 0.3:
                return self._pot_raise(v, 0.6)
            return Action("c")

        po = v.pot_odds()
        if v.can_raise:
            if adj > 0.78 or (spr <= 1.5 and adj > 0.60):
                return self._pot_raise(v, 1.0)
        after_behind = min(v.stacks[me] - v.to_call, v.stacks[op])
        if after_behind <= 0:
            return Action("c") if adj > po - 0.01 else Action("f")
        if after_behind < 1.0 * (v.pot + v.to_call):
            # committed: calling leaves less than a pot behind, so the next
            # pot-limit bet is all in. Price the decision as the whole stack.
            need = (v.to_call + after_behind) / (v.pot + v.to_call + 2 * after_behind)
            if v.can_raise and adj > need + 0.08:
                return self._raise(v, v.max_raise_to)
            return Action("c") if adj > need else Action("f")
        return Action("c") if adj > po + 0.03 else Action("f")
