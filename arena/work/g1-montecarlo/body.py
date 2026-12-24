
# ---------------------------------------------------------------------------
# Range-weighted Monte Carlo bot.
# The opponent's hand is a weight over 1326 combos, updated by a likelihood
# model of each of their actions; my equity against that range is estimated
# with Monte Carlo runouts (vectorised numpy evaluator), and each candidate
# action is scored by expected value using the same response model.
# ---------------------------------------------------------------------------

EQ = np.frombuffer(bytes.fromhex(EQHEX), dtype=np.uint8).reshape(169, 169).astype(np.float64) / 255.0
PCT = np.array([preflop_percentile((int(a), int(b))) for a, b in COMBOS])
CLS = np.array([hand_class(int(a), int(b)) for a, b in COMBOS], np.int64)
CARD_COMBOS = [np.where((COMBOS[:, 0] == c) | (COMBOS[:, 1] == c))[0] for c in range(52)]

RUNOUTS = {3: 32, 4: 24, 5: 1}
RESPECT = 0.05
TV = 0.65      # opponent value-bet threshold (equity vs random)
TR = 0.82      # opponent raise threshold
WID = 0.045    # softness of postflop thresholds
PWID = 0.03    # softness of preflop percentile thresholds
FLOOR = 0.03   # every action has some chance with any hand

# preflop situation priors: key (opp_seat, raises before) -> (raise, call) freq
PRIORS = {(0, 0): (0.6, 0.25), (1, 0): (0.3, 0.7), (1, 1): (0.15, 0.5),
          (0, 1): (0.15, 0.55), (0, 2): (0.25, 0.45), (1, 2): (0.25, 0.45),
          (0, 3): (0.4, 0.45), (1, 3): (0.4, 0.45)}
PRIOR_N = 6.0


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class Bot:
    name = "g1-montecarlo"

    def __init__(self):
        self.rng = np.random.default_rng(12345)
        self.stats = {k: [0.0, 0.0, 0.0] for k in PRIORS}
        self.m = [0.03, 0.03, 0.03, 0.03]   # opponent call margin over pot odds, by street
        self.ugrid = np.array([0.0, 0.1, 0.25, 0.5, 0.75, 1.0])
        prior = np.array([0.0, 0.3, 0.3, 0.0, -0.5, -1.0])      # log-prior favouring a sane model
        self.ull = [prior.copy(), prior.copy()]                  # preflop, postflop
        self.uu = [0.1, 0.1]                # share of opponent actions unrelated to hand strength
        self.betfrac = 0.7                  # opponent's typical bet, share of pot
        self.b = [0.0, 0.5, 0.25, 0.25]     # opponent bluff/c-bet freq by street
        self.br = 0.05                      # opponent bluff-raise freq
        self.hid = None
        self.rules = None

    # ------------------------------------------------------------------ model
    def freq(self, key):
        k = (key[0], min(key[1], 3))
        pr, pc = PRIORS[k]
        n, nr, nc = self.stats[k]
        fr = (nr + PRIOR_N * pr) / (n + PRIOR_N)
        fc = (nc + PRIOR_N * pc) / (n + PRIOR_N)
        return fr, fc

    def pre_resp(self, key, xtop):
        fr, fc = self.freq(key)
        tr = xtop * fr
        tc = xtop * min(1.0, fr + fc)
        pr = sig((tr - PCT) / (0.006 + 0.04 * tr))
        pcont = np.maximum(sig((tc - PCT) / (0.006 + 0.04 * tc)), pr)
        pr = FLOOR / 3 + (1 - FLOOR) * pr
        pcont = FLOOR * 2 / 3 + (1 - FLOOR) * pcont
        return 1.0 - pcont, pcont - pr, pr     # fold, call, raise

    def post_bet_prob(self, street, s, aggr):
        se = s - RESPECT * aggr
        sv = sig((se - TV) / WID)
        p = sv + (1 - sv) * self.b[street]
        return FLOOR / 2 + (1 - FLOOR) * p

    def post_resp(self, s, aggr, po, street):
        se = s - RESPECT * aggr
        sr = sig((se - TR) / WID)
        sc = sig((se - (po + self.m[0])) / WID)
        pr = sr + (1 - sr) * (1 - sc) * self.br
        pc = (1 - sr) * sc
        pr = FLOOR / 3 + (1 - FLOOR) * pr
        pc = FLOOR / 3 + (1 - FLOOR) * pc
        return 1.0 - pr - pc, pc, pr

    # ------------------------------------------------------------- per hand
    def new_hand(self, hid, hole, seat, rules):
        self.hid = hid
        self.hole = (int(hole[0]), int(hole[1]))
        self.seat = seat
        self.rules = rules
        self.w = np.ones(NC)
        for c in self.hole:
            self.w[CARD_COMBOS[c]] = 0.0
        self.xtop = 1.0
        self.done = 0
        self.cache = {}
        self.lrec = []
        self.myclass = hand_class(self.hole[0], self.hole[1])
        self.mycombo = int(np.where((COMBOS[:, 0] == min(self.hole)) & (COMBOS[:, 1] == max(self.hole)))[0][0])

    def street_data(self, street, board):
        """Monte Carlo runouts for this street: opponent combo strength vs a random hand
        and my showdown equity against each combo."""
        if street in self.cache:
            return self.cache[street]
        board = [int(c) for c in board[:[0, 3, 4, 5][street]]]
        dead = set(self.hole) | set(board)
        idx = np.ones(NC, bool)
        for c in dead:
            idx[CARD_COMBOS[c]] = False
        idx = np.where(idx)[0]
        deck = np.array([c for c in range(52) if c not in dead], np.int64)
        need = 5 - len(board)
        R = RUNOUTS[len(board)]
        if need == 0:
            boards = np.array([board], np.int64)
        elif need == 1:
            pick = self.rng.choice(len(deck), min(R, len(deck)), replace=False)
            boards = np.array([board + [int(deck[p])] for p in pick], np.int64)
        else:
            rows = []
            for _ in range(R):
                p = self.rng.choice(len(deck), need, replace=False)
                rows.append(board + [int(deck[q]) for q in p])
            boards = np.array(rows, np.int64)
        S = eval32(boards, idx).astype(np.int64)                       # (R, C)
        M = eval32(boards, np.array([self.mycombo]))[:, 0].astype(np.int64)
        if need:
            bmask = np.zeros(len(boards), np.int64)
            for k in range(len(board), 5):
                bmask |= np.int64(1) << boards[:, k]
            V = (COMBO_MASK[idx][None, :] & bmask[:, None]) == 0
        else:
            V = np.ones(S.shape, bool)
        Sm = np.where(V, S, -1)
        nval = V.sum(1)
        ninv = S.shape[1] - nval
        nr, ncol = S.shape
        key = (Sm + 1) + (np.arange(nr, dtype=np.int64) << 26)[:, None]
        flat = key.ravel()
        srt = np.sort(flat)
        lo = np.searchsorted(srt, flat, "left").reshape(nr, ncol)
        hi = np.searchsorted(srt, flat, "right").reshape(nr, ncol)
        base = (np.arange(nr) * ncol + ninv)[:, None]
        pct = (lo + hi - 1 - 2 * base) / 2.0 / np.maximum(nval - 1, 1)[:, None]
        Vf = V.astype(np.float64)
        cnt = np.maximum(Vf.sum(0), 1.0)
        s = (pct * Vf).sum(0) / cnt
        win = (M[:, None] > S) + 0.5 * (M[:, None] == S)
        e = (win * Vf).sum(0) / cnt
        sf = np.zeros(NC)
        ef = np.zeros(NC)
        sf[idx] = s
        ef[idx] = e
        live = np.zeros(NC)
        live[idx] = 1.0
        out = (sf, ef, live)
        self.cache[street] = out
        return out

    # --------------------------------------------------- history processing
    def replay(self, history, board, learn_upto=None):
        """Walk the hand; apply opponent actions not yet processed. Returns state."""
        ante = self.rules.ante
        stack = self.rules.stack_bb * 100
        pot = 2 * ante + 150
        com = [50, 100]
        stk = [stack - 50 - ante, stack - 100 - ante]
        street = 0
        raises = 0
        aggr = 0          # my bets/raises so far (what opponents "respect")
        opp = 1 - self.seat
        for i, (st, seat, kind, amount) in enumerate(history):
            if st != street:
                street = st
                com = [0, 0]
            to_call = com[1 - seat] - com[seat]
            if seat == opp and i >= self.done:
                self.observe(street, board, kind, pot, to_call, raises, aggr, amount, com[seat])
            if kind == "call":
                pay = min(to_call, stk[seat])
                com[seat] += pay
                stk[seat] -= pay
                pot += pay
            elif kind in ("bet", "raise"):
                pay = amount - com[seat]
                com[seat] = amount
                stk[seat] -= pay
                pot += pay
                if street == 0:
                    raises += 1
                if seat == self.seat:
                    aggr += 1
        self.done = len(history)
        return pot, raises, aggr, stk

    def observe(self, street, board, kind, pot, to_call, raises, aggr, amount, mycom):
        opp = 1 - self.seat
        if street == 0:
            key = (opp, min(raises, 3))
            pf, pc, pr = self.pre_resp(key, self.xtop)
            st = self.stats[key]
            st[0] += 1
            fr, fc = self.freq(key)
            if kind in ("bet", "raise"):
                st[1] += 1
                lik = pr
                self.xtop *= fr
            elif kind in ("call", "check"):
                st[2] += 1
                lik = pc
                self.xtop *= min(1.0, fr + fc)
            else:
                return
            self.apply(lik, 0)
        else:
            if street not in self.cache:
                return
            s, e, live = self.cache[street]
            w = self.w * live
            tot = w.sum()
            if tot <= 0:
                return
            if to_call == 0:
                pb = self.post_bet_prob(street, s, aggr)
                bet = 1.0 if kind in ("bet", "raise") else 0.0
                pred = (w * pb).sum() / tot
                self.b[street] = float(np.clip(self.b[street] + 0.03 * (bet - pred), 0.0, 0.95))
                if bet:
                    if pot > 0 and amount > 0:
                        self.betfrac = 0.95 * self.betfrac + 0.05 * min(1.2, amount / pot)
                self.apply(pb if bet else (1.0 - pb), 1)
            else:
                po = to_call / (pot + to_call)
                pf, pc, pr = self.post_resp(s, aggr, po, street)
                pfold = (w * pf).sum() / tot
                praise = (w * pr).sum() / tot
                fold = 1.0 if kind == "fold" else 0.0
                rz = 1.0 if kind in ("bet", "raise") else 0.0
                self.m[0] = float(np.clip(self.m[0] + 0.03 * (fold - pfold), -0.3, 0.3))
                self.br = float(np.clip(self.br + 0.02 * (rz - praise), 0.0, 0.6))
                if kind == "fold":
                    return
                self.apply(pr if rz else pc, 1)
        tot = self.w.sum()
        if tot <= 1e-12:
            self.w = np.ones(NC)
            for c in self.hole:
                self.w[CARD_COMBOS[c]] = 0.0
        else:
            self.w /= tot

    def apply(self, lik, ph):
        w = self.w
        tot = w.sum()
        avg = (w * lik).sum() / tot if tot > 0 else 0.5
        self.lrec.append((lik, avg, ph))
        u = self.uu[ph]
        self.w = w * (u * avg + (1.0 - u) * lik)

    def blend(self, p, w, ph):
        u = self.uu[ph]
        if u < 0.02:
            return p
        avg = (w * p).sum() / max(w.sum(), 1e-12)
        return u * avg + (1.0 - u) * p

    def learn_showdown(self, combo):
        for lik, avg, ph in self.lrec:
            p = self.ugrid * avg + (1.0 - self.ugrid) * lik[combo]
            self.ull[ph] += np.log(np.maximum(p, 1e-6))
        for ph in (0, 1):
            post = np.exp(self.ull[ph] - self.ull[ph].max())
            self.uu[ph] = float((post * self.ugrid).sum() / post.sum())

    # ------------------------------------------------------------ decisions
    @staticmethod
    def ev_raise(w, e, pf, pc, pr, pot, inv, c_o, rr_amt, k, allin=False):
        """EV (relative to folding now) of putting `inv` more chips in, opponent needing
        c_o to call. If they re-raise by rr_amt we call or fold, whichever is better."""
        W = w.sum()
        if W <= 0:
            return -inv
        fold = (w * pf).sum() / W * pot
        kc = 1.0 if allin else k
        call = (w * pc * (e * kc * (pot + inv + c_o) - inv)).sum() / W
        wr = (w * pr).sum()
        if wr > 0:
            err = (w * pr * e).sum() / wr
            p1 = pot + inv + c_o
            kk = 1.0 if allin else k
            ev_rr = max(-inv, err * kk * (p1 + 2 * rr_amt) - inv - rr_amt) if rr_amt > 0 else \
                err * kk * p1 - inv
            rr = wr / W * ev_rr
        else:
            rr = 0.0
        return fold + call + rr

    @staticmethod
    def ev_passive(w, e, pb, pot, cost, bet, k):
        """Check/limp with the opponent still to act: they bet `bet` with prob pb."""
        W = w.sum()
        if W <= 0:
            return -cost
        p0 = pot + cost
        quiet = (w * (1 - pb) * (e * k * p0 - cost)).sum() / W
        wb = (w * pb).sum()
        if wb > 0:
            eb = (w * pb * e).sum() / wb
            face = max(-cost, eb * k * (p0 + 2 * bet) - cost - bet)
            quiet += wb / W * face
        return quiet

    def raise_sizes(self, view):
        if not view.can_raise:
            return []
        out = set()
        for f in (0.5, 0.8, 1.0):
            out.add(int(pot_size_raise_to(view, f)))
        out.add(int(view.max_raise_to))
        return sorted(a for a in out if view.min_raise_to <= a <= view.max_raise_to)

    def act(self, view):
        if view.hand_id != self.hid:
            self.new_hand(view.hand_id, view.hole, view.seat, view.rules)
        if view.street > 0:
            self.street_data(view.street, view.board)
        pot, raises, aggr, stk = self.replay(view.history, view.board)
        seat = view.seat
        opp = 1 - seat
        mycom = view.committed[seat]
        oppcom = view.committed[opp]
        to_call = view.to_call
        w = self.w
        if view.street == 0:
            e = EQ[self.myclass, CLS]
            k = 1.0 if seat == 0 else 0.88
        else:
            s, e, live = self.cache[view.street]
            w = w * live
            k = 1.0 if seat == 0 else 0.95
        cands = []
        if to_call > 0:
            cands.append((0.0, Action("f")))
        # passive option
        if view.street == 0:
            if seat == 0 and raises == 0 and not view.history:      # limp
                pf, pc, pr = self.pre_resp((opp, 0), self.xtop)
                pr = self.blend(pr, w, 0)
                iso = 250
                cands.append((self.ev_passive(w, e, pr, view.pot, to_call, iso, k), Action("c")))
            else:
                cost = to_call
                cands.append(((w * (e * k * (view.pot + cost) - cost)).sum() / max(w.sum(), 1e-12),
                              Action("c")))
        else:
            if to_call == 0 and seat == 1:      # check, opponent may bet
                pb = self.blend(self.post_bet_prob(view.street, s, aggr), w, 1)
                cands.append((self.ev_passive(w, e, pb, view.pot, 0, int(self.betfrac * view.pot), k),
                              Action("c")))
            else:
                cost = to_call
                cands.append(((w * (e * k * (view.pot + cost) - cost)).sum() / max(w.sum(), 1e-12),
                              Action("c")))
        # raises
        for amt in self.raise_sizes(view):
            inv = amt - mycom
            c_o = amt - oppcom
            if inv <= 0 or c_o <= 0:
                continue
            p_after = view.pot + inv + c_o
            opp_left = view.stacks[opp] - c_o
            my_left = view.stacks[seat] - inv
            rr_amt = max(0, min(p_after, opp_left, my_left))
            if view.street == 0:
                pf, pc, pr = self.pre_resp((opp, min(raises + 1, 3)), self.xtop)
            else:
                po = c_o / (view.pot + inv + c_o)
                pf, pc, pr = self.post_resp(s, aggr + 1, po, view.street)
            ph = 0 if view.street == 0 else 1
            pf, pc, pr = self.blend(pf, w, ph), self.blend(pc, w, ph), self.blend(pr, w, ph)
            if rr_amt <= 0:
                pc = pc + pr
                pr = pr * 0.0
            allin = min(my_left, opp_left) <= 0.15 * p_after
            ev = self.ev_raise(w, e, pf, pc, pr, view.pot, inv, c_o, rr_amt, k, allin)
            cands.append((ev, Action("r", amt)))
        best = max(cands, key=lambda t: t[0])
        return best[1]

    def hand_over(self, record, seat):
        if self.rules is None:
            return
        if self.hid != record.hand_id:
            hole = record.holes[seat]
            if hole is None:
                return
            self.new_hand(record.hand_id, hole, seat, self.rules)
        hist = [(a["street"], a["seat"], a["kind"], a.get("amount", 0)) for a in record.actions
                if "seat" in a and a["kind"] in ("fold", "check", "call", "bet", "raise")]
        self.replay(hist, record.board)
        oh = record.holes[1 - seat]
        if record.showdown and oh is not None:
            a, b = min(oh), max(oh)
            self.learn_showdown(int(a * (103 - a) // 2 + b - a - 1))
