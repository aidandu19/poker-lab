"""Abstract betting tree for heads-up no-limit hold'em (100bb deep).

The real game allows any bet size; the solver plays a menu of sizes and
the agent maps real bets onto the nearest menu size at play time. The
menu is the main lever on tree size, and these choices follow what
public solver work uses for compact heads-up trees:
  preflop: open 2.5bb, 3-bet/4-bet to 3x the last bet, all-in
  postflop: bet 1/3 pot, 3/4 pot, all-in; raise to 3x, all-in
  at most 4 bets or raises per street
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..engine import BB, SB

STACK = 100 * BB
MAX_RAISES = 4
POST_BETS = (0.33, 0.75)
FOLD, CALL, RAISE = 0, 1, 2
DECISION, FOLD_END, SHOWDOWN, CHANCE = 0, 1, 2, 3
MAXA = 5


@dataclass
class Tree:
    kind: np.ndarray
    player: np.ndarray
    street: np.ndarray
    nact: np.ndarray
    child: np.ndarray       # [N, MAXA]
    act_kind: np.ndarray    # [N, MAXA]
    act_to: np.ndarray      # [N, MAXA]  street raise-to amount (raises), else 0
    t0: np.ndarray          # total committed by seat 0 at node
    t1: np.ndarray
    c0: np.ndarray          # street committed at node
    c1: np.ndarray
    folder: np.ndarray
    info_base: np.ndarray   # offset into the infoset table, -1 for non-decisions
    n_info: int
    labels: list = field(default_factory=list)   # human-readable path per node

    @property
    def n(self):
        return len(self.kind)


def build(buckets=(169, 30, 30, 30)) -> Tree:
    rows = []

    def add(**kw):
        rows.append(kw)
        return len(rows) - 1

    def raise_sizes(street, c, to_act, nraises, t):
        me, opp = c[to_act], c[1 - to_act]
        stack_left = STACK - t[to_act]
        max_to = me + stack_left
        opp_max = c[1 - to_act] + (STACK - t[1 - to_act])
        max_to = min(max_to, opp_max)
        if max_to <= opp:
            return []
        pot = t[0] + t[1]
        last = max(opp - me, BB)
        sizes = []
        if nraises < MAX_RAISES:
            if street == 0:
                cand = [250] if nraises == 0 and opp == BB else [opp * 3]
            elif opp == 0:
                cand = [int(round(pot * f)) for f in POST_BETS]
            else:
                cand = [opp * 3]
            for x in cand:
                x = max(x, opp + last)
                if x < max_to * 0.8:          # near-all-in sizes collapse into all-in
                    sizes.append(int(x))
        sizes.append(int(max_to))
        return sorted(set(sizes))

    def node(street, to_act, c, t, nraises, acted, label):
        idx = add(kind=DECISION, player=to_act, street=street, c=tuple(c), t=tuple(t),
                  label=label, acts=[])
        other = 1 - to_act
        to_call = c[other] - c[to_act]
        acts = []
        if to_call > 0:
            acts.append((FOLD, 0, add(kind=FOLD_END, player=-1, street=street, c=tuple(c),
                                      t=tuple(t), folder=to_act, label=label + " f", acts=[])))
        # check / call
        nc, nt = list(c), list(t)
        pay = min(to_call, STACK - t[to_act])
        nc[to_act] += pay
        nt[to_act] += pay
        nacted = list(acted)
        nacted[to_act] = True
        lab = label + (" c" if to_call else " x")
        allin = nt[0] == STACK or nt[1] == STACK
        if to_call > 0 or nacted[other]:
            # street closes
            if street == 3 or allin:
                ch = add(kind=SHOWDOWN, player=-1, street=street, c=tuple(nc), t=tuple(nt),
                         label=lab, acts=[])
            elif street == 0 and to_call > 0 and c[other] == BB and to_act == 0:
                # SB limps: BB still has the option
                ch = node(0, 1, nc, nt, nraises, nacted, lab)
            else:
                ch = add(kind=CHANCE, player=-1, street=street, c=tuple(nc), t=tuple(nt),
                         label=lab + " /", acts=[])
                rows[ch]["next"] = node(street + 1, 1, [0, 0], nt, 0, [False, False], lab + " /")
        else:
            ch = node(street, other, nc, nt, nraises, nacted, lab)
        acts.append((CALL, 0, ch))
        for to in raise_sizes(street, c, to_act, nraises, t):
            rc, rt = list(c), list(t)
            pay = to - c[to_act]
            rc[to_act] = to
            rt[to_act] += pay
            ch = node(street, other, rc, rt, nraises + 1, [False, False],
                      label + f" r{to}")
            acts.append((RAISE, to, ch))
        rows[idx]["acts"] = acts
        return idx

    node(0, 0, [SB, BB], [SB, BB], 0, [False, False], "")
    n = len(rows)
    kind = np.array([r["kind"] for r in rows], np.int64)
    player = np.array([r["player"] for r in rows], np.int64)
    street = np.array([r["street"] for r in rows], np.int64)
    nact = np.zeros(n, np.int64)
    child = -np.ones((n, MAXA), np.int64)
    act_kind = -np.ones((n, MAXA), np.int64)
    act_to = np.zeros((n, MAXA), np.int64)
    for i, r in enumerate(rows):
        if r["kind"] == CHANCE:
            child[i, 0] = r["next"]
            nact[i] = 1
        for k, (ak, to, ch) in enumerate(r["acts"]):
            child[i, k] = ch
            act_kind[i, k] = ak
            act_to[i, k] = to
        if r["kind"] == DECISION:
            nact[i] = len(r["acts"])
    assert nact.max() <= MAXA
    t0 = np.array([r["t"][0] for r in rows], np.int64)
    t1 = np.array([r["t"][1] for r in rows], np.int64)
    c0 = np.array([r["c"][0] for r in rows], np.int64)
    c1 = np.array([r["c"][1] for r in rows], np.int64)
    folder = np.array([r.get("folder", -1) for r in rows], np.int64)
    info_base = -np.ones(n, np.int64)
    off = 0
    for i in range(n):
        if kind[i] == DECISION:
            info_base[i] = off
            off += buckets[street[i]]
    return Tree(kind, player, street, nact, child, act_kind, act_to, t0, t1, c0, c1, folder,
                info_base, off, [r["label"] for r in rows])
