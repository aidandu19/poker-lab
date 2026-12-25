"""g1-shortstack: shallow-stack (30bb, ante, pot-limit) commitment bot.

Core ideas
- Antes make the pot 2.5bb before action: open wide from the button, defend wide.
- Pot-limit preflop: open = pot (4bb), 3-bet = pot (13bb), 4-bet = all in.
  After a 3-bet SPR is ~0.6 so any hand worth 3-bet-calling is committed.
- Postflop decisions keyed off stack-to-pot ratio (SPR): at low SPR, hands with
  enough equity against the opponent's betting range get all the money in;
  at higher SPR we bet pot-ish with value to build the pot so the river is all-in.
- Light opponent model (preflop raise rate, postflop aggression, fold-to-bet)
  scales how much a bet is respected and how often we bluff.
"""
from pokerlab.engine import Action
from pokerlab.lab.api import equity, preflop_percentile


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


class Bot:
    name = "g1-shortstack"

    def __init__(self):
        # opponent stats with priors
        self.opp_pf_chances = 4.0
        self.opp_pf_raises = 1.2          # prior ~30% raise rate
        self.opp_post_acts = 6.0
        self.opp_post_aggr = 2.0          # prior ~33% bets/raises
        self.opp_faced_bet = 6.0
        self.opp_fold_bet = 2.4           # prior 40% fold to bet

    # ---------------------------------------------------------------- stats
    def hand_over(self, record, seat):
        opp = 1 - seat
        pf_seen = False
        pf_raised = False
        facing = False
        for a in record.actions:
            s = a.get("seat")
            k = a.get("kind")
            st = a.get("street", 0)
            if k in ("post", "ante", "deal") or s is None:
                if k == "deal":
                    facing = False
                continue
            if s == opp:
                if st == 0:
                    pf_seen = True
                    if k == "raise":
                        pf_raised = True
                else:
                    self.opp_post_acts += 1
                    if k in ("bet", "raise"):
                        self.opp_post_aggr += 1
                    if facing:
                        self.opp_faced_bet += 1
                        if k == "fold":
                            self.opp_fold_bet += 1
                    facing = False
            else:
                if st > 0:
                    facing = k in ("bet", "raise")
        if pf_seen:
            self.opp_pf_chances += 1
            if pf_raised:
                self.opp_pf_raises += 1

    @property
    def pfr(self):
        return self.opp_pf_raises / self.opp_pf_chances

    @property
    def aggr(self):
        return self.opp_post_aggr / self.opp_post_acts

    @property
    def fold_rate(self):
        return self.opp_fold_bet / self.opp_faced_bet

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
        p = preflop_percentile(v)                 # 0 best .. 1 worst
        me, op = v.seat, 1 - v.seat
        opp_c = v.committed[op]
        raises = sum(1 for h in v.history if h[2] == "raise")
        loose = clamp((self.pfr - 0.3) / 0.6, 0.0, 1.0)   # 0 tight .. 1 maniac
        eff = min(v.stacks[0] + v.committed[0], v.stacks[1] + v.committed[1])

        # SB first in: pot-sized open (4bb) with a wide range; antes pay for it.
        if me == 0 and not v.history:
            if p < 0.78 and v.can_raise:
                return self._pot_raise(v)
            return Action("c")                    # complete the rest (50 into 300)

        # BB facing a limp
        if v.to_call == 0:
            if p < 0.40 and v.can_raise:
                return self._pot_raise(v)
            return Action("c")

        po = v.pot_odds()
        # how much of our effective stack is already/would be in: commitment
        commit_after_call = (opp_c + 0.0) / max(eff, 1)

        # Facing a first raise (open or iso)
        if raises == 1:
            three = 0.13 + 0.10 * loose
            if p < three and v.can_raise:
                return self._pot_raise(v)        # pot 3-bet -> SPR < 1, committed
            # defend range widens with price; antes give good odds
            size_bb = opp_c / 100.0
            defend = 0.80 if size_bb <= 2.6 else 0.70 if size_bb <= 4.1 else 0.45
            defend += 0.10 * loose
            if me == 0:                           # we limped, got iso'd
                defend = 0.45 + 0.15 * loose
            return Action("c") if p < defend else Action("f")

        # Facing a 3-bet or more: SPR is tiny; shove or call with committing hands
        if commit_after_call > 0.6 or not v.can_raise:
            call_thr = 0.20 + 0.18 * loose
            if po < 0.40:
                call_thr += 0.05
            return Action("c") if p < call_thr else Action("f")
        four = 0.09 + 0.12 * loose
        if p < four:
            return self._raise(v, v.max_raise_to)
        call_thr = 0.22 + 0.15 * loose
        return Action("c") if p < call_thr else Action("f")

    # ---------------------------------------------------------------- postflop
    def _postflop(self, v):
        me, op = v.seat, 1 - v.seat
        eq = equity(v, samples=160)
        behind = min(v.stacks[0], v.stacks[1])
        spr = behind / max(v.pot, 1)
        opp_bets_hand = sum(1 for h in v.history if h[1] == op and h[2] in ("bet", "raise") and h[0] > 0)
        opp_bets_street = sum(1 for h in v.history if h[1] == op and h[2] in ("bet", "raise")
                              and h[0] == v.street)
        # respect for opponent aggression: passive players' bets mean more
        respect = clamp(0.16 - 0.22 * self.aggr, 0.02, 0.14)
        adj = eq - respect * opp_bets_hand - 0.04 * opp_bets_street
        pf_raises = [h for h in v.history if h[0] == 0 and h[2] == "raise"]
        was_pfr = bool(pf_raises) and pf_raises[-1][1] == me
        hid = (v.hand_id * 2654435761 + v.street * 97 + len(v.history) * 13) % 1000 / 1000.0

        if v.to_call == 0:
            # commitment: low SPR + decent hand -> bet pot (gets it in by next street)
            if spr <= 1.3 and adj > 0.55 and v.can_raise:
                return self._pot_raise(v, 1.0)
            if adj > 0.66 and v.can_raise:
                frac = 1.0 if spr <= 3 else 0.75
                return self._pot_raise(v, frac)
            # bluff / c-bet scaled by opponent's fold rate
            fr = self.fold_rate
            bluff_freq = clamp((fr - 0.25) * 1.6, 0.0, 0.8)
            if v.street == 1 and was_pfr:
                bluff_freq = clamp(bluff_freq + 0.15, 0.0, 0.85)
            elif v.street == 3:
                bluff_freq *= 0.6
            if v.can_raise and adj < 0.5 and hid < bluff_freq and fr > 0.3:
                return self._pot_raise(v, 0.6)
            return Action("c")

        po = v.pot_odds()
        # facing a bet
        if v.can_raise:
            if adj > 0.80 or (spr <= 1.5 and adj > 0.62):
                return self._pot_raise(v, 1.0)
        # commit rule: if calling leaves little behind relative to the pot, call wider
        after_behind = v.stacks[me] - v.to_call
        if after_behind < 0.35 * (v.pot + v.to_call) and adj > po - 0.02:
            return Action("c")
        margin = 0.03
        return Action("c") if adj > po + margin else Action("f")
