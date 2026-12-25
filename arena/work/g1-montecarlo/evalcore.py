import numpy as np

_BITS = (1 << np.arange(13)).astype(np.int64)
_BX = np.concatenate([_BITS, np.zeros(1, np.int64)])   # index -1 -> 0


def _mk_tables():
    n = 8192
    t5 = np.zeros(n, np.int64)
    st = np.full(n, -1, np.int64)
    hi = np.full(n, -1, np.int64)
    pop = np.zeros(n, np.int64)
    for m in range(n):
        out = 0
        got = 0
        for r in range(12, -1, -1):
            if m >> r & 1:
                if hi[m] < 0:
                    hi[m] = r
                pop[m] += 1
                if got < 5:
                    out = out << 4 | r
                    got += 1
        while got < 5:
            out <<= 4
            got += 1
        t5[m] = out
        for h in range(12, 3, -1):
            need = 0x1F << (h - 4)
            if m & need == need:
                st[m] = h
                break
        if st[m] < 0 and m & 0x100F == 0x100F:
            st[m] = 3
    return t5, st, hi, pop


T5, STR, HI, POP = _mk_tables()

COMBOS = np.array([(a, b) for a in range(52) for b in range(a + 1, 52)], np.int64)
NC = len(COMBOS)
_CR = COMBOS >> 2
_CS = COMBOS & 3
HC = np.zeros((NC, 13), np.int8)
np.add.at(HC, (np.arange(NC), _CR[:, 0]), 1)
np.add.at(HC, (np.arange(NC), _CR[:, 1]), 1)
CM = _BITS[_CR[:, 0]] | _BITS[_CR[:, 1]]
CSM = np.zeros((NC, 4), np.int64)
for k in range(2):
    CSM[np.arange(NC), _CS[:, k]] |= _BITS[_CR[:, k]]
COMBO_MASK = (np.int64(1) << COMBOS[:, 0]) | (np.int64(1) << COMBOS[:, 1])


def eval_batch(boards, idx):
    """boards: (R,5) int array; idx: (C,) combo indices. Returns (R,C) scores
    identical to pokerlab.cards.evaluate."""
    R = boards.shape[0]
    br = boards >> 2
    bs = boards & 3
    bc = np.zeros((R, 13), np.int8)
    rr = np.arange(R)
    bm = np.zeros(R, np.int64)
    bsm = np.zeros((R, 4), np.int64)
    for k in range(boards.shape[1]):
        bc[rr, br[:, k]] += 1
        bm |= _BITS[br[:, k]]
        bsm[rr, bs[:, k]] |= _BITS[br[:, k]]
    counts = bc[:, None, :] + HC[idx][None, :, :]
    allm = bm[:, None] | CM[idx][None, :]
    sm = bsm[:, None, :] | CSM[idx][None, :, :]
    pc = POP[sm]
    fm = np.where(pc >= 5, sm, 0).sum(-1)
    m4 = (counts == 4).astype(np.int64) @ _BITS
    m3 = (counts == 3).astype(np.int64) @ _BITS
    m2 = (counts == 2).astype(np.int64) @ _BITS
    q = HI[m4]
    t = HI[m3]
    t2 = HI[m3 & ~_BX[t]]
    p1 = HI[m2]
    p2 = HI[m2 & ~_BX[p1]]
    sf = STR[fm]
    st = STR[allm]
    out = T5[allm]                                                     # high card
    out = np.where(p1 >= 0, (1 << 20) | (p1 << 16) | ((T5[allm & ~_BX[p1]] >> 8) << 4), out)
    out = np.where(p2 >= 0, (2 << 20) | (p1 << 16) | (p2 << 12)
                   | ((T5[allm & ~_BX[p1] & ~_BX[p2]] >> 16) << 8), out)
    out = np.where(t >= 0, (3 << 20) | (t << 16) | ((T5[allm & ~_BX[t]] >> 12) << 8), out)
    out = np.where(st >= 0, (4 << 20) | (st << 16), out)
    out = np.where(fm > 0, (5 << 20) | T5[fm], out)
    fh = (t >= 0) & ((t2 >= 0) | (p1 >= 0))
    out = np.where(fh, (6 << 20) | (t << 16) | (np.maximum(t2, p1) << 12), out)
    out = np.where(q >= 0, (7 << 20) | (q << 16) | ((T5[allm & ~_BX[q]] >> 16) << 12), out)
    out = np.where(sf >= 0, (8 << 20) | (sf << 16), out)
    return out


_CA = _CR[:, 0]
_CB = _CR[:, 1]
_SA = _CS[:, 0]
_SB = _CS[:, 1]
_BA = _BITS[_CA]
_BB = _BITS[_CB]
_PAIR = _CA == _CB


def eval_fast(boards, idx):
    """Same result as eval_batch, using per-board count masks adjusted by the two hole cards."""
    R = boards.shape[0]
    rr = np.arange(R)
    br = boards >> 2
    bs = boards & 3
    bc = np.zeros((R, 13), np.int64)
    scnt = np.zeros((R, 4), np.int64)
    bsm = np.zeros((R, 4), np.int64)
    for k in range(boards.shape[1]):
        bc[rr, br[:, k]] += 1
        scnt[rr, bs[:, k]] += 1
        bsm[rr, bs[:, k]] |= _BITS[br[:, k]]
    bmk = [((bc == j).astype(np.int64) @ _BITS) for j in range(5)]   # board masks by count
    fs = np.argmax(scnt, 1)
    fbm = np.where(scnt[rr, fs] >= 3, bsm[rr, fs], -1)              # -1: no flush possible
    ca_r = _CA[idx]
    cb_r = _CB[idx]
    ba = _BA[idx][None, :]
    bb = _BB[idx][None, :]
    pair = _PAIR[idx][None, :]
    na = bc[:, ca_r] + 1 + pair
    nb = bc[:, cb_r] + 1
    keep = ~(ba | bb)
    allm = (bmk[0][:, None] ^ 8191) | ba | bb
    m2 = (bmk[2][:, None] & keep) | np.where(na == 2, ba, 0) | np.where((nb == 2) & ~pair, bb, 0)
    m3 = (bmk[3][:, None] & keep) | np.where(na == 3, ba, 0) | np.where((nb == 3) & ~pair, bb, 0)
    m4 = (bmk[4][:, None] & keep) | np.where(na == 4, ba, 0) | np.where((nb == 4) & ~pair, bb, 0)
    fsv = fs[:, None]
    fm = np.where(fbm[:, None] >= 0,
                  np.maximum(fbm[:, None], 0) | np.where(_SA[idx][None, :] == fsv, ba, 0)
                  | np.where(_SB[idx][None, :] == fsv, bb, 0), 0)
    fm = np.where(POP[fm] >= 5, fm, 0)
    q = HI[m4]
    t = HI[m3]
    t2 = HI[m3 & ~_BX[t]]
    p1 = HI[m2]
    p2 = HI[m2 & ~_BX[p1]]
    sf = STR[fm]
    st = STR[allm]
    out = T5[allm]
    out = np.where(p1 >= 0, (1 << 20) | (p1 << 16) | ((T5[allm & ~_BX[p1]] >> 8) << 4), out)
    out = np.where(p2 >= 0, (2 << 20) | (p1 << 16) | (p2 << 12)
                   | ((T5[allm & ~_BX[p1] & ~_BX[p2]] >> 16) << 8), out)
    out = np.where(t >= 0, (3 << 20) | (t << 16) | ((T5[allm & ~_BX[t]] >> 12) << 8), out)
    out = np.where(st >= 0, (4 << 20) | (st << 16), out)
    out = np.where(fm > 0, (5 << 20) | T5[fm], out)
    fh = (t >= 0) & ((t2 >= 0) | (p1 >= 0))
    out = np.where(fh, (6 << 20) | (t << 16) | (np.maximum(t2, p1) << 12), out)
    out = np.where(q >= 0, (7 << 20) | (q << 16) | ((T5[allm & ~_BX[q]] >> 16) << 12), out)
    out = np.where(sf >= 0, (8 << 20) | (sf << 16), out)
    return out


I32 = np.int32
T5i = T5.astype(I32)
STRi = STR.astype(I32)
HIi = HI.astype(I32)
POPi = POP.astype(I32)
_BITSi = _BITS.astype(I32)
_BXi = _BX.astype(I32)
_CAi = _CA.astype(I32)
_CBi = _CB.astype(I32)
_SAi = _SA.astype(I32)
_SBi = _SB.astype(I32)
_BAi = _BA.astype(I32)
_BBi = _BB.astype(I32)
_Z = I32(0)


def eval32(boards, idx):
    """Same result as eval_batch (int32 arithmetic, count masks adjusted per hole card)."""
    R = boards.shape[0]
    rr = np.arange(R)
    br = boards >> 2
    bs = boards & 3
    bc = np.zeros((R, 13), I32)
    scnt = np.zeros((R, 4), I32)
    bsm = np.zeros((R, 4), I32)
    for k in range(boards.shape[1]):
        bc[rr, br[:, k]] += 1
        scnt[rr, bs[:, k]] += 1
        bsm[rr, bs[:, k]] |= _BITSi[br[:, k]]
    bmk = [((bc == j).astype(I32) @ _BITSi).astype(I32)[:, None] for j in range(5)]
    fs = np.argmax(scnt, 1)
    hasf = scnt[rr, fs] >= 3
    ba = _BAi[idx][None, :]
    bb = _BBi[idx][None, :]
    ca = _CAi[idx]
    cb = _CBi[idx]
    pair = (ca == cb)[None, :]
    na = bc[:, ca] + I32(1) + pair.astype(I32)
    nb = bc[:, cb] + I32(1)
    nb = np.where(pair, I32(9), nb)
    keep = ~(ba | bb)
    allm = (bmk[0] ^ I32(8191)) | ba | bb
    m2 = (bmk[2] & keep) | np.where(na == 2, ba, _Z) | np.where(nb == 2, bb, _Z)
    m3 = (bmk[3] & keep) | np.where(na == 3, ba, _Z) | np.where(nb == 3, bb, _Z)
    m4 = (bmk[4] & keep) | np.where(na == 4, ba, _Z) | np.where(nb == 4, bb, _Z)
    if hasf.any():
        fsv = fs[:, None].astype(I32)
        fbm = np.where(hasf, bsm[rr, fs], 0).astype(I32)[:, None]
        fm = fbm | np.where(_SAi[idx][None, :] == fsv, ba, _Z) | np.where(_SBi[idx][None, :] == fsv, bb, _Z)
        fm = np.where(hasf[:, None] & (np.take(POPi, fm) >= 5), fm, _Z)
    else:
        fm = np.zeros(allm.shape, I32)
    q = np.take(HIi, m4)
    t = np.take(HIi, m3)
    p1 = np.take(HIi, m2)
    p2 = np.take(HIi, m2 & ~np.take(_BXi, p1))
    st = np.take(STRi, allm)
    out = np.take(T5i, allm)
    out = np.where(p1 >= 0, (1 << 20) | (p1 << 16) | ((np.take(T5i, allm & ~np.take(_BXi, p1)) >> 8) << 4), out)
    out = np.where(p2 >= 0, (2 << 20) | (p1 << 16) | (p2 << 12)
                   | ((np.take(T5i, allm & ~np.take(_BXi, p1) & ~np.take(_BXi, p2)) >> 16) << 8), out)
    if (t >= 0).any():
        t2 = np.take(HIi, m3 & ~np.take(_BXi, t))
        out = np.where(t >= 0, (3 << 20) | (t << 16) | ((np.take(T5i, allm & ~np.take(_BXi, t)) >> 12) << 8), out)
        out = np.where(st >= 0, (4 << 20) | (st << 16), out)
        out = np.where(fm > 0, (5 << 20) | np.take(T5i, fm), out)
        fh = (t >= 0) & ((t2 >= 0) | (p1 >= 0))
        out = np.where(fh, (6 << 20) | (t << 16) | (np.maximum(t2, p1) << 12), out)
    else:
        out = np.where(st >= 0, (4 << 20) | (st << 16), out)
        out = np.where(fm > 0, (5 << 20) | np.take(T5i, fm), out)
    if (q >= 0).any():
        out = np.where(q >= 0, (7 << 20) | (q << 16) | ((np.take(T5i, allm & ~np.take(_BXi, q)) >> 16) << 12), out)
    if (fm > 0).any():
        sf = np.take(STRi, fm)
        out = np.where(sf >= 0, (8 << 20) | (sf << 16), out)
    return out
