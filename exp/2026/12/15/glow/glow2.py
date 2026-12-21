import argparse
import sys
import time
from pathlib import Path

import numba as nb
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "14/clock"))
from clock import sheet


@nb.njit(cache=True)
def will(o, b0):
    return b0 / (1.0 + o)


@nb.njit(cache=True)
def run(
    nbr,
    fp_ptr,
    fp_idx,
    cap,
    S,
    b0,
    kappa,
    ticks,
    init,
    seed,
    rec_from,
    q,
    cs,
    fa,
    use_shells,
    period,
    randpick,
    vcount,
):
    np.random.seed(seed)
    K = nbr.shape[0]
    n = np.full(K, init, np.int64)
    occ = np.zeros((K, S + 1), np.int64)
    nsh = len(q)
    sh = np.zeros((K, nsh), np.int64)
    occ_t = np.zeros(S + 1)
    em_cont = np.zeros(S + 1, np.int64)
    em_line = np.zeros(S + 1, np.int64)
    hl = np.zeros(cap + 1, np.int64)
    order = np.arange(K)
    phase = np.random.randint(0, 1 << 30, K)
    cand = np.zeros(12, np.int64)
    for t in range(ticks):
        newocc = np.zeros((K, S + 1), np.int64)
        for k in range(K):
            for s in range(1, S + 1):
                for _ in range(occ[k, s]):
                    j = nbr[k, np.random.randint(0, 12)]
                    newocc[k if j < 0 else j, s] += 1
        occ = newocc
        np.random.shuffle(order)
        for k in order:
            if (t + phase[k]) % period[k] != 0:
                continue
            for s in range(S, 0, -1):
                while occ[k, s] > 0:
                    a, b = fp_ptr[s, k], fp_ptr[s, k + 1]
                    tot = 0
                    room = 0
                    for ii in range(a, b):
                        tot += n[fp_idx[ii]]
                        room += cap - n[fp_idx[ii]]
                    if room < s:
                        break
                    m = b - a
                    v_after = (
                        kappa / ((tot + s) / m + 1.0)
                        if vcount
                        else kappa * (cap * m - tot - s) / (cap * m)
                    )
                    if s * v_after > will(occ[k, s] - 1, b0):
                        left = s
                        while left > 0:
                            best, bn = -1, cap + 1
                            for ii in range(a, b):
                                j = fp_idx[ii]
                                if n[j] < bn:
                                    bn, best = n[j], j
                            n[best] += 1
                            left -= 1
                        occ[k, s] -= 1
                    else:
                        break
            if use_shells:
                for i in range(nsh):
                    outer_full = True
                    for i2 in range(i):
                        if sh[k, i2] < cs[i2]:
                            outer_full = False
                    if (
                        outer_full
                        and sh[k, i] < cs[i]
                        and n[k] >= q[i]
                        and n[k] >= fa[i] * cap
                    ):
                        n[k] -= q[i]
                        sh[k, i] += 1
                    elif (
                        sh[k, i] > 0 and n[k] + q[i] <= cap and n[k] < fa[i] * cap * 0.8
                    ):
                        n[k] += q[i]
                        sh[k, i] -= 1
                for i in range(nsh - 1, -1, -1):
                    if sh[k, i] > 0 and q[i] <= S:
                        v = (
                            kappa / (n[k] + 1.0)
                            if vcount
                            else kappa * (cap - n[k]) / cap
                        )
                        if will(occ[k, q[i]], b0) - q[i] * v > 0:
                            sh[k, i] -= 1
                            occ[k, q[i]] += 1
                            if t >= rec_from:
                                em_line[q[i]] += 1
                            break
            best_s, best_g = 0, 0.0
            for s in range(1, S + 1):
                a, b = fp_ptr[s, k], fp_ptr[s, k + 1]
                tot = 0
                for ii in range(a, b):
                    tot += n[fp_idx[ii]]
                if tot < s:
                    continue
                m = b - a
                v = (
                    kappa / (tot / m + 1.0)
                    if vcount
                    else kappa * (cap * m - tot) / (cap * m)
                )
                g = will(occ[k, s], b0) - s * v
                if g > best_g:
                    best_g, best_s = g, s
            if best_s > 0:
                a, b = fp_ptr[best_s, k], fp_ptr[best_s, k + 1]
                left = best_s
                while left > 0:
                    best, bn = -1, -1
                    for ii in range(a, b):
                        j = fp_idx[ii]
                        if n[j] > bn:
                            bn, best = n[j], j
                    n[best] -= 1
                    left -= 1
                occ[k, best_s] += 1
                if t >= rec_from:
                    em_cont[best_s] += 1
            else:
                hk = cap / (cap - n[k] + 1)
                if randpick == 2:
                    j = nbr[k, np.random.randint(0, 12)]
                    if n[k] > 0 and j >= 0 and n[j] < cap:
                        n[k] -= 1
                        n[j] += 1
                elif randpick == 1:
                    nc = 0
                    for mm in range(12):
                        j = nbr[k, mm]
                        if j >= 0 and n[j] < cap and cap / (cap - n[j]) < hk:
                            cand[nc] = j
                            nc += 1
                    if n[k] > 0 and nc > 0:
                        j = cand[np.random.randint(0, nc)]
                        n[k] -= 1
                        n[j] += 1
                else:
                    bj, bc = -1, 1e300
                    for mm in range(12):
                        j = nbr[k, mm]
                        if j >= 0 and n[j] < cap:
                            c = cap / (cap - n[j]) + 1e-9 * np.random.random()
                            if c < bc:
                                bc, bj = c, j
                    if n[k] > 0 and bj >= 0 and hk > bc:
                        n[k] -= 1
                        n[bj] += 1
        if t >= rec_from:
            for s in range(S + 1):
                occ_t[s] += occ[:, s].sum()
            for k in range(K):
                hl[n[k]] += 1
    return n, occ, sh, occ_t, em_cont, em_line, hl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--R", type=int, default=16)
    ap.add_argument("--cap", type=int, default=60)
    ap.add_argument("--S", type=int, default=24)
    ap.add_argument("--b0", type=float, default=1.0)
    ap.add_argument("--kappa", type=float, default=0.1)
    ap.add_argument("--init", type=int, default=20)
    ap.add_argument("--r0", type=float, default=0.0)
    ap.add_argument("--shells", default="")
    ap.add_argument("--clock", type=int, default=1)
    ap.add_argument("--vcount", action="store_true")
    ap.add_argument("--randpick", type=int, default=0)
    ap.add_argument("--ticks", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    t0 = time.time()
    P, nbr = sheet(a.R)
    K = len(P)
    tree = cKDTree(P)
    ptr = np.zeros((a.S + 1, K + 1), np.int64)
    idx = []
    off = 0
    for s in range(a.S + 1):
        r = a.r0 / max(s, 1) if a.r0 > 0 else 0.0
        lists = tree.query_ball_point(P, r + 1e-6)
        for k in range(K):
            ptr[s, k] = off
            l = sorted(lists[k]) if r >= 1 else [k]
            idx += l
            off += len(l)
        ptr[s, K] = off
    idx = np.array(idx, np.int64)
    if a.shells:
        q = np.array([int(x) for x in a.shells.split(",")], np.int64)
    else:
        q = np.array([1], np.int64)
    cs = np.full(len(q), 2, np.int64)
    fa = np.linspace(0.2, 0.6, len(q))
    period = np.random.default_rng(a.seed + 7).integers(1, a.clock + 1, K)
    rec_from = a.ticks // 2
    n, occ, sh, occ_t, ec, el, hl = run(
        nbr,
        ptr,
        idx,
        a.cap,
        a.S,
        a.b0,
        a.kappa,
        a.ticks,
        a.init,
        a.seed,
        rec_from,
        q,
        cs,
        fa,
        bool(a.shells),
        period,
        a.randpick,
        a.vcount,
    )
    span = a.ticks - rec_from
    o = occ_t[1:] / span / K
    s = np.arange(1, a.S + 1)
    fps = [ptr[x, 1] - ptr[x, 0] for x in (1, 2, 4, 8, 16)]
    E_box = (s * occ[:, 1:].sum(0)).sum()
    E_sh = (sh * q[None, :]).sum() if a.shells else 0
    print(
        f"glow2: {K} sites, cap {a.cap}, per-packet willingness b0/(1+n), keep-value {'kappa/(n+1)' if a.vcount else 'kappa (cap-n)/cap'} kappa {a.kappa}, footprint radius "
        f"{'r0/s, r0 ' + str(a.r0) + ' (sites at s 1,2,4,8,16: ' + str(fps) + ')' if a.r0 else 'single site'}, shells "
        f"{a.shells or 'none'}, init {a.init}/site | lattice {n.sum()}, shells {E_sh}, box {E_box} | {time.time() - t0:.0f}s"
    )
    hn = hl / hl.sum()
    vals = np.arange(len(hn))
    mu = (vals * hn).sum()
    sd = np.sqrt(((vals - mu) ** 2 * hn).sum())
    print(
        f"  context: own clocks 1-{a.clock} ticks, conduction {['cheapest neighbour', 'random cheaper neighbour', 'random neighbour (no cost)'][a.randpick]} | "
        f"lattice content mean {mu:.2f} sd {sd:.2f} (geometric would be {np.sqrt(mu * (mu + 1)):.2f}); P(n >= mean+5) {hn[vals >= mu + 5].sum():.4f}"
    )
    print("  box packets per site by size: " + " ".join(f"{x:.4f}" for x in o))
    pos = o > 0
    if pos.sum() > 3:
        sl = np.polyfit(s[pos][2:], np.log(o[pos][2:]), 1)[0]
        print(
            f"  log-slope (s >= 3) {sl:.3f} -> T {-1 / sl:.2f}; mean size {(s * o).sum() / o.sum():.2f}; ratios n(s+1)/n(s): "
            + " ".join(
                f"{o[i + 1] / o[i]:.2f}" for i in range(min(12, len(o) - 1)) if o[i] > 0
            )
        )
    if a.shells:
        tot = ec.sum() + el.sum()
        print(
            f"  emitted: continuum {ec.sum() / max(tot, 1):.3f}, shell lines {el.sum() / max(tot, 1):.3f} (at sizes {q.tolist()}: "
            f"{[int(el[x]) for x in q if x <= a.S]}); shell fill {(sh / cs).mean(0).round(3).tolist()}"
        )


if __name__ == "__main__":
    main()
