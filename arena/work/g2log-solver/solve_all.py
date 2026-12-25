"""Offline: postflop BR trees + preflop BR (169 classes) for each field archetype.
Writes tables.py (literals) for the bot."""
import sys, time, json
import numpy as np
sys.path.insert(0, '.')
import pf
from pokerlab.solver.equity_matrix import load as load_eq
from pokerlab.agents.styles import PREFLOP_PCT, STYLES

EQ, W = load_eq()
_ds = [np.load('deals_%d.npz' % i) for i in (1, 2)]
E, SD, PCT, CL = [np.concatenate([_ds[0][k], _ds[1][k][:40000]]) for k in ('E', 'SD', 'PCT', 'CL')]
NB = pf.NB
EDGES = [np.quantile(E[:, 0, s], np.linspace(0, 1, NB + 1)[1:-1]) for s in range(3)]
CPCT = PREFLOP_PCT  # class -> pct (class upper endpoint, as style bots threshold)
ITERS = 2


def band_prob(lo, hi):
    """P(opp class pct in [lo,hi) | our class) with card removal. -> (169,)"""
    m = ((CPCT >= lo) & (CPCT < hi)).astype(float) if hi > lo else np.zeros(169)
    return (W * m).sum(1) / W.sum(1)


def allin_eq(lo, hi):
    m = ((CPCT >= lo) & (CPCT < hi)).astype(float)
    den = (W * m).sum(1)
    return np.where(den > 0, (W * m * EQ).sum(1) / np.maximum(den, 1e-9), 0.5)


def allin_val(lo, hi):
    return allin_eq(lo, hi) * 2 * pf.STACK - pf.STACK


CEQ = (W * EQ).sum(1) / W.sum(1)  # class eq vs random


def solve_tree(nm, lo, hi, t_each, aggr, ip):
    m = (PCT[:, 1] >= lo) & (PCT[:, 1] < hi)
    if m.sum() < 300:
        return None, None
    S = pf.Solver(pf.Model(nm), E[m, 0], E[m, 1], SD[m], EDGES)
    v, ch = S.solve(pf.make_root(int(t_each), aggr, ip), iters=ITERS)
    cl = CL[m, 0]
    n = np.bincount(cl, minlength=169)
    s = np.bincount(cl, weights=v, minlength=169)
    mean = s / np.maximum(n, 1)
    # shrink to smooth fit on class equity vs random
    ok = n > 0
    coef = np.polyfit(CEQ[ok], mean[ok], 3, w=np.sqrt(n[ok]))
    fit = np.polyval(coef, CEQ)
    k = 60.0
    val = (n * mean + k * fit) / (n + k)
    table = {key: ''.join(S.labels[key][c] for c in S.strat[key])
             for key in S.strat if S.wsum[key].sum() > 0}
    return table, val


PARAMS = {}
for k, st in STYLES.items():
    key = {"Nit": "nit", "TAG": "tag", "LAG": "lag", "Calling station": "station", "Maniac": "maniac"}[st.name]
    PARAMS[key] = dict(open=st.open_pct, limp=st.limp_pct, iso=st.iso_pct, defend=st.defend_pct,
                       tb=st.threebet_pct, fb=st.fourbet_pct, c3=st.call3_pct, os=int(st.open_size * 100), three=lambda s: 3 * s)
PARAMS['potodds'] = dict(open=0.5, limp=0.5, iso=0.5, defend=1.01, tb=0.5, fb=0.5, c3=1.01, os=325, three=lambda s: int(2.5 * s + 75))


def style_solve(nm):
    P = PARAMS[nm]
    out = {"pf": {}, "pre": {}}
    t0 = time.time()
    # ---------------- we are SB (seat 0, IP postflop) ----------------
    ev = {}
    ev['f'] = np.full(169, -100.0)
    # limp
    if P['iso'] < 1:
        tb, vL = solve_tree(nm, P['iso'], 1.01, 150, 0, 1)
        out['pf']['L'] = tb
    p_iso = band_prob(0, P['iso'])
    if P['iso'] > 0.005:
        tb, vLI = solve_tree(nm, 0, P['iso'], 400, 0, 1)
        out['pf']['LI'] = tb
        R = 600
        iso = P['iso']
        pi = band_prob(0, iso)
        q4 = band_prob(0, min(P['fb'], iso)) / np.maximum(pi, 1e-9)
        qc = band_prob(min(P['fb'], iso), min(P['c3'], iso)) / np.maximum(pi, 1e-9)
        qf = np.clip(1 - q4 - qc, 0, 1)
        a4 = allin_val(0, min(P['fb'], iso))
        out['pre']['sb_vs4l'] = ''.join(np.where(a4 > -(R + 50.0), 'c', 'f'))
        if qc.mean() > 0.01:
            tbr, vLR = solve_tree(nm, min(P['fb'], iso), min(P['c3'], iso), R + 50, 1, 1)
            if tbr is not None:
                out['pf']['LR'] = tbr
            else:
                vLR = allin_val(min(P['fb'], iso), min(P['c3'], iso))
        else:
            vLR = np.zeros(169)
        evr = qf * 400.0 + qc * vLR + q4 * np.maximum(a4, -(R + 50.0))
        Mi = np.stack([np.full(169, -150.0), vLI, evr])
        vs_iso = Mi.max(0)
        li_choice = np.array(['fcr'[i] for i in Mi.argmax(0)])
    else:
        vs_iso = np.zeros(169); li_choice = np.array(['f'] * 169)
    ev['l'] = (1 - p_iso) * vL + p_iso * vs_iso
    # opens
    sub3 = {}
    for s, lab in ((200, 'o2'), (400, 'o4')):
        p3 = band_prob(0, P['tb']); pc = band_prob(P['tb'], P['defend']); pfo = 1 - p3 - pc
        tb, vO = solve_tree(nm, P['tb'], P['defend'], s + 50, 1, 1)
        out['pf']['O%d' % (s // 100)] = tb
        # vs 3bet to 3s: fold / call (3bet pot tree) / shove
        three = P['three'](s)
        fold3 = -(s + 50.0)
        callr = max(P['fb'], P['c3'] * 0.6)
        pcall_sh = np.where(band_prob(0, P['tb']) > 0, band_prob(0, min(callr, P['tb'])) / np.maximum(band_prob(0, P['tb']), 1e-9), 0)
        sh = pcall_sh * allin_val(0, min(callr, P['tb'])) + (1 - pcall_sh) * (three + 50.0)
        tb3, v3c = solve_tree(nm, 0, P['tb'], min(three, 2900) + 50, 1, 1)
        if tb3 is None:
            v3c = allin_val(0, P['tb']) * 0.9
        else:
            out['pf']['3C%d' % (s // 100)] = tb3
        opts3 = np.stack([np.full(169, fold3), v3c, sh])
        c3 = opts3.argmax(0)
        sub3[lab] = ''.join('fcs'[i] for i in c3)
        v3 = opts3.max(0)
        ev[lab] = pfo * 150.0 + pc * vO + p3 * v3
    acts = ['f', 'l', 'o2', 'o4']
    if 0: out['dbg'] = {a: [round(x / 100, 2) for x in ev[a]] for a in ev}
    if 0: out['dbg']['vL'] = [round(x / 100, 2) for x in vL]
    if 0: out['dbg']['vO4'] = [round(x / 100, 2) for x in vO]
    M = np.stack([ev[a] for a in acts])
    ch = M.argmax(0)
    out['pre']['sb'] = ''.join('flLO'[i] for i in ch)  # L = open 2bb, O = open 4bb
    out['pre']['sb_vs3_2'] = sub3['o2']
    out['pre']['sb_vs3_4'] = sub3['o4']
    out['pre']['sb_vsiso'] = ''.join(li_choice)
    sb_ev = (M.max(0) * W.sum(1)).sum() / W.sum()
    # ---------------- we are BB (seat 1, OOP postflop) ----------------
    s = P['os']
    tb, vC = solve_tree(nm, 0, P['open'], s + 50, 0, 0)
    out['pf']['C'] = tb
    fold = np.full(169, -150.0)
    po = band_prob(0, P['open'])
    q4 = band_prob(0, min(P['fb'], P['open'])) / np.maximum(po, 1e-9)
    qc = band_prob(min(P['fb'], P['open']), min(P['c3'], P['open'])) / np.maximum(po, 1e-9)
    qf = np.clip(1 - q4 - qc, 0, 1)
    cols = [fold, vC]
    labs = 'fc'
    for lab, T, tname, v4name in (('3', 3 * s + 100, 'B3', 'bb_vs4'), ('n', 2 * s - 100, 'B3n', 'bb_vs4n')):
        a4 = allin_val(0, P['fb'])
        v4 = np.maximum(a4, -(T + 50.0))
        out['pre'][v4name] = ''.join(np.where(a4 > -(T + 50.0), 'c', 'f'))
        if qc.mean() > 0.01:
            tb3, vB3 = solve_tree(nm, min(P['fb'], P['open']), min(P['c3'], P['open']), T + 50, 1, 0)
            if tb3 is None:
                vB3 = allin_val(P['fb'], P['c3'])
            else:
                out['pf'][tname] = tb3
        else:
            vB3 = np.zeros(169)
        cols.append(qf * (s + 50.0) + qc * vB3 + q4 * v4)
        labs += lab
    M = np.stack(cols)
    ch = M.argmax(0)
    out['pre']['bb_vsopen'] = ''.join(labs[i] for i in ch)
    bb_open_ev = M.max(0)
    if P['limp'] > 0:
        lo, hi = P['open'], P['open'] + P['limp']
        tb, vBL = solve_tree(nm, lo, hi, 150, 0, 0)
        out['pf']['BL'] = tb
        tb, vBI = solve_tree(nm, max(lo, P['tb']), min(hi, P['defend']), 450, 1, 0)
        out['pf']['BI'] = tb
        pl = band_prob(lo, hi)
        qcall = band_prob(max(lo, P['tb']), min(hi, P['defend'])) / np.maximum(pl, 1e-9)
        evI = qcall * vBI + (1 - qcall) * 150.0
        ch = np.where(evI > vBL, 'i', 'k')
        out['pre']['bb_vslimp'] = ''.join(ch)
    print(nm, 'SB ev/hand %.2f bb' % (sb_ev / 100), 'time %.0fs' % (time.time() - t0), flush=True)
    return out


def solve_tree_w(nm, wv, t_each, aggr, ip):
    """Postflop BR tree with opponent class weights wv (169,)."""
    dw = wv[CL[:, 1]]
    m = dw > 1e-4
    S = pf.Solver(pf.Model(nm), E[m, 0], E[m, 1], SD[m], EDGES)
    w0 = dw[m]
    S.init_w = w0
    v, ch = S.solve(pf.make_root(int(t_each), aggr, ip), iters=ITERS)
    cl = CL[m, 0]
    n = np.bincount(cl, weights=w0, minlength=169)
    s_ = np.bincount(cl, weights=v * w0, minlength=169)
    cnt = np.bincount(cl, minlength=169)
    mean = s_ / np.maximum(n, 1e-9)
    ok = cnt > 0
    coef = np.polyfit(CEQ[ok], mean[ok], 3, w=np.sqrt(cnt[ok]))
    fit = np.polyval(coef, CEQ)
    k = 60.0
    val = (cnt * mean + k * fit) / (cnt + k)
    table = {key: ''.join(S.labels[key][c] for c in S.strat[key]) for key in S.strat if S.wsum[key].sum() > 0}
    return table, val


def wprob(vec):
    return (W * vec[None, :]).sum(1) / W.sum(1)


def wallin(vec):
    den = (W * vec[None, :]).sum(1)
    return np.where(den > 1e-9, (W * vec[None, :] * EQ).sum(1) / np.maximum(den, 1e-9), 0.5) * 6000 - 3000


def solverfit_solve():
    F = {k: np.array(v) for k, v in json.load(open('solverfit2.json')).items()}
    nm = 'solver'
    out = {"pf": {}, "pre": {}}
    # SB
    pk, pr = F['vslimp'][:, 1], F['vslimp'][:, 2]
    tb, vL = solve_tree_w(nm, pk, 150, 0, 1); out['pf']['L'] = tb
    tb, vLI = solve_tree_w(nm, pr, 300, 0, 1); out['pf']['LI'] = tb
    fr_, cr_, rr_ = F['vsLR'][:, 0], F['vsLR'][:, 1], F['vsLR'][:, 2]
    tb, vLR = solve_tree_w(nm, pr * cr_, 450, 1, 1); out['pf']['LR'] = tb
    a4 = wallin(pr * rr_)
    out['pre']['sb_vs4l'] = ''.join(np.where(a4 > -450, 'c', 'f'))
    ppr = np.maximum(wprob(pr), 1e-9)
    evr = (wprob(pr * fr_) * 350 + wprob(pr * cr_) * vLR + wprob(pr * rr_) * np.maximum(a4, -450.0)) / ppr
    Mi = np.stack([np.full(169, -150.0), vLI, evr])
    out['pre']['sb_vsiso'] = ''.join('fcr'[i] for i in Mi.argmax(0))
    ev = {'f': np.full(169, -100.0), 'l': wprob(pk) * vL + wprob(pr) * Mi.max(0)}
    for s, spot, sh in ((200, 'vs2', 'vsshove2'), (400, 'vs4', 'vsshove4')):
        f, c, r = F[spot][:, 0], F[spot][:, 1], F[spot][:, 2]
        tb, vO = solve_tree_w(nm, c, s + 50, 1, 1); out['pf']['O%d' % (s // 100)] = tb
        cs = F[sh][:, 1] + F[sh][:, 2]
        three = 3 * s
        pr3 = wprob(r)
        pcall = wprob(r * cs) / np.maximum(pr3, 1e-9)
        shv = pcall * wallin(r * cs) + (1 - pcall) * (three + 50.0)
        tb3, v3c = solve_tree_w(nm, r, three + 50, 1, 1); out['pf']['3C%d' % (s // 100)] = tb3
        opts3 = np.stack([np.full(169, -(s + 50.0)), v3c, shv])
        out['pre']['sb_vs3_%d' % (s // 100)] = ''.join('fcs'[i] for i in opts3.argmax(0))
        ev['o%d' % (s // 100)] = wprob(f) * 150 + wprob(c) * vO + pr3 * opts3.max(0)
    acts = ['f', 'l', 'o2', 'o4']
    M = np.stack([ev[a] for a in acts])
    out['pre']['sb'] = ''.join('flLO'[i] for i in M.argmax(0))
    sb_ev = (M.max(0) * W.sum(1)).sum() / W.sum()
    # BB
    lp, op = F['sb'][:, 1], F['sb'][:, 2]
    tb, vC = solve_tree_w(nm, op, 300, 0, 0); out['pf']['C'] = tb
    f3, c3, r3 = F['vs3b'][:, 0], F['vs3b'][:, 1], F['vs3b'][:, 2]
    tb, vB3 = solve_tree_w(nm, op * c3, 900, 1, 0); out['pf']['B3'] = tb
    po = wprob(op)
    a4 = wallin(op * r3)
    v4 = np.maximum(a4, -900.0)
    out['pre']['bb_vs4'] = ''.join(np.where(a4 > -900, 'c', 'f'))
    ev3 = (wprob(op * f3) * 300 + wprob(op * c3) * vB3 + wprob(op * r3) * v4) / np.maximum(po, 1e-9)
    fn, cn, rn = F['vs3bmin'][:, 0], F['vs3bmin'][:, 1], F['vs3bmin'][:, 2]
    tb, vB3n = solve_tree_w(nm, op * cn, 450, 1, 0); out['pf']['B3n'] = tb
    a4n = wallin(op * rn)
    out['pre']['bb_vs4n'] = ''.join(np.where(a4n > -450, 'c', 'f'))
    ev3n = (wprob(op * fn) * 300 + wprob(op * cn) * vB3n + wprob(op * rn) * np.maximum(a4n, -450.0)) / np.maximum(po, 1e-9)
    M = np.stack([np.full(169, -150.0), vC, ev3, ev3n])
    out['pre']['bb_vsopen'] = ''.join('fc3n'[i] for i in M.argmax(0))
    fi, ci, ri = F['vsiso'][:, 0], F['vsiso'][:, 1], F['vsiso'][:, 2]
    tb, vBL = solve_tree_w(nm, lp, 150, 0, 0); out['pf']['BL'] = tb
    tb, vBI = solve_tree_w(nm, lp * ci, 450, 1, 0); out['pf']['BI'] = tb
    pl = np.maximum(wprob(lp), 1e-9)
    ai = wallin(lp * ri)
    evI = (wprob(lp * fi) * 150 + wprob(lp * ci) * vBI + wprob(lp * ri) * np.maximum(ai, -450.0)) / pl
    out['pre']['bb_vslimp'] = ''.join(np.where(evI > vBL, 'i', 'k'))
    out['pre']['bb_vsisoraise'] = ''.join(np.where(ai > -450, 'c', 'f'))
    print('solverfit SB ev %.2f' % (sb_ev / 100), flush=True)
    return out


def random_solve():
    nm = 'random'
    out = {"pf": {}, "pre": {}}
    A = allin_val(0, 1.01)
    tb, vL = solve_tree(nm, 0, 1.01, 150, 0, 1); out['pf']['L'] = tb
    tb, vLI = solve_tree(nm, 0, 1.01, 350, 0, 1); out['pf']['LI'] = tb
    li = np.maximum(vLI, -150.0)
    out['pre']['sb_vsiso'] = ''.join(np.where(vLI > -150, 'c', 'f'))
    ev = {'f': np.full(169, -100.0), 'l': 0.7 * vL + 0.3 * li}
    for s, lab in ((200, 'o2'), (400, 'o4')):
        tb, vO = solve_tree(nm, 0, 1.01, s + 50, 1, 1); out['pf']['O%d' % (s // 100)] = tb
        three = 2.5 * s
        sh = 0.55 * (three + 50) + 0.45 * A
        opts3 = np.stack([np.full(169, -(s + 50.0)), A, sh])
        out['pre']['sb_vs3_%d' % (s // 100)] = ''.join('fcs'[i] for i in opts3.argmax(0))
        ev[lab] = 0.25 * 150 + 0.45 * vO + 0.3 * opts3.max(0)
    acts = ['f', 'l', 'o2', 'o4']
    M = np.stack([ev[a] for a in acts])
    out['pre']['sb'] = ''.join('flLO'[i] for i in M.argmax(0))
    tb, vC = solve_tree(nm, 0, 1.01, 350, 0, 0); out['pf']['C'] = tb
    tb, vB3 = solve_tree(nm, 0, 1.01, 1050, 1, 0); out['pf']['B3'] = tb
    allc = np.maximum(A, -1050.0)
    ev3 = 0.25 * 350 + 0.45 * vB3 + 0.3 * allc
    M = np.stack([np.full(169, -150.0), vC, ev3])
    out['pre']['bb_vsopen'] = ''.join('fc3'[i] for i in M.argmax(0))
    out['pre']['bb_vs4'] = ''.join(np.where(A > -1050, 'c', 'f'))
    tb, vBL = solve_tree(nm, 0, 1.01, 150, 0, 0); out['pf']['BL'] = tb
    tb, vBI = solve_tree(nm, 0, 1.01, 450, 1, 0); out['pf']['BI'] = tb
    evI = 0.25 * 150 + 0.45 * vBI + 0.3 * np.maximum(A, -450.0)
    out['pre']['bb_vslimp'] = ''.join(np.where(evI > vBL, 'i', 'k'))
    out['pre']['bb_vsisoraise'] = ''.join(np.where(A > -450, 'c', 'f'))
    print('random done', flush=True)
    return out


if __name__ == '__main__':
    names = sys.argv[1:]
    res = {}
    for nm in names:
        res[nm] = random_solve() if nm == 'random' else (solverfit_solve() if nm == 'solverfit' else style_solve(nm))
    json.dump({'edges': [list(map(float, e)) for e in EDGES], 'res': res}, open('sol_%s.json' % '_'.join(names), 'w'))
