"""Exact solution of the heads-up push/fold game with CFR+.

The small blind either shoves S big blinds or folds; the big blind calls
or folds. Hands are the 169 preflop classes, with card removal carried by
the joint combo weights. Because the game is small we can compute the
best response exactly, so exploitability (how much a perfect adversary
could win against the strategy) is measured, not estimated.

Units: big blinds per hand for values, milli-big-blinds (mbb) for
exploitability, the convention in the computer-poker literature.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .equity_matrix import load


@dataclass
class PushFoldSolution:
    stack_bb: float
    shove: np.ndarray            # P(shove | SB class), length 169
    call: np.ndarray             # P(call | BB class)
    game_value_sb: float         # bb per hand to the SB at equilibrium
    exploitability_mbb: float
    curve: list                  # [(iteration, exploitability_mbb)]
    ev_shove: np.ndarray         # SB EV of shoving each class vs the BB's strategy
    ev_call: np.ndarray          # BB EV of calling each class vs the SB's strategy


class PushFoldGame:
    def __init__(self, stack_bb: float, E=None, W=None):
        if E is None:
            E, W = load()
        self.S = float(stack_bb)
        self.E = E.astype(np.float64)
        self.W = W.astype(np.float64)
        self.wi = self.W.sum(1)          # combos-weighted prior of each class

    # SB payoff when SB holds i, BB holds j
    def sb_payoffs(self):
        S = self.S
        showdown = self.E * 2 * S - S
        return showdown

    def ev_sb_actions(self, q):
        """EV to SB of shoving each class, vs BB call strategy q (fold = -0.5)."""
        sd = self.sb_payoffs()
        num = self.W @ (1 - q) * 1.0 + (self.W * sd) @ q
        return num / self.wi

    def ev_bb_actions(self, p):
        """EV to BB of calling each class vs SB shove strategy p, relative to folding.

        Returned as absolute bb: folding to a shove = -1, calling = showdown.
        Only hands where SB shoved matter; normalised over shoving mass."""
        S = self.S
        sd_bb = (1 - self.E.T) * 2 * S - S     # BB holds j vs SB i -> [j, i]
        mass = self.W.T @ p
        call = (self.W.T * sd_bb) @ p
        with np.errstate(invalid="ignore", divide="ignore"):
            ev_call = np.where(mass > 0, call / mass, 0.0)
        return ev_call, mass

    def value_sb(self, p, q):
        ev_shove = self.ev_sb_actions(q)
        per = p * ev_shove + (1 - p) * -0.5
        return float((self.wi * per).sum() / self.wi.sum())

    def exploitability(self, p, q):
        ev_shove = self.ev_sb_actions(q)
        br_sb = float((self.wi * np.maximum(ev_shove, -0.5)).sum() / self.wi.sum())
        # BB best response vs p: in each class pick max(call, fold)
        ev_call, mass = self.ev_bb_actions(p)
        total = self.wi.sum()
        sb_fold_mass = float((self.wi * (1 - p)).sum())
        # BB gets +0.5 when SB folds; when SB shoves, BB picks best of call/fold
        br_bb = (sb_fold_mass * 0.5 + float((mass * np.maximum(ev_call, -1.0)).sum())) / total
        v = self.value_sb(p, q)
        return (br_sb - v + br_bb + v) / 2 * 1000.0   # mbb per hand, averaged over seats

    def solve(self, iterations: int = 2000, log_every: int = 10) -> PushFoldSolution:
        n = 169
        rp = np.zeros((n, 2))
        rq = np.zeros((n, 2))
        sp = np.zeros(n)
        sq = np.zeros(n)
        wsum = 0.0
        curve = []
        p = np.full(n, 0.5)
        q = np.full(n, 0.5)
        for t in range(1, iterations + 1):
            # regret matching+
            pos = np.maximum(rp, 0)
            tot = pos.sum(1)
            p = np.where(tot > 0, pos[:, 0] / np.where(tot > 0, tot, 1), 0.5)
            ev_shove = self.ev_sb_actions(q)
            v = p * ev_shove + (1 - p) * -0.5
            rp[:, 0] = np.maximum(rp[:, 0] + ev_shove - v, 0)
            rp[:, 1] = np.maximum(rp[:, 1] + -0.5 - v, 0)
            pos = np.maximum(rp, 0)
            tot = pos.sum(1)
            p_new = np.where(tot > 0, pos[:, 0] / np.where(tot > 0, tot, 1), 0.5)
            # BB update alternates (uses the SB's latest strategy)
            posq = np.maximum(rq, 0)
            totq = posq.sum(1)
            q = np.where(totq > 0, posq[:, 0] / np.where(totq > 0, totq, 1), 0.5)
            ev_call, mass = self.ev_bb_actions(p_new)
            vq = q * ev_call + (1 - q) * -1.0
            rq[:, 0] = np.maximum(rq[:, 0] + mass * (ev_call - vq), 0)
            rq[:, 1] = np.maximum(rq[:, 1] + mass * (-1.0 - vq), 0)
            posq = np.maximum(rq, 0)
            totq = posq.sum(1)
            q_new = np.where(totq > 0, posq[:, 0] / np.where(totq > 0, totq, 1), 0.5)
            # linear averaging, the CFR+ convention
            sp += t * p_new
            sq += t * q_new
            wsum += t
            q = q_new
            if t % log_every == 0 or t in (1, 2, 5):
                curve.append((t, self.exploitability(sp / wsum, sq / wsum)))
        P, Q = sp / wsum, sq / wsum
        ev_call, _ = self.ev_bb_actions(P)
        return PushFoldSolution(self.S, P, Q, self.value_sb(P, Q), self.exploitability(P, Q),
                                curve, self.ev_sb_actions(Q), ev_call)
