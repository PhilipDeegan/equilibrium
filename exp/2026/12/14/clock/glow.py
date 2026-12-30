import argparse
import sys
import time
from pathlib import Path

import numba as nb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clock import sheet


@nb.njit(cache=True)
def hold(n, cap, j):
    return cap / (cap - n + j)


@nb.njit(cache=True)
def run(nbr, cap, S, b0, ticks, drive, drive_at, init, closed, seed, rec_from, absorb):
    np.random.seed(seed)
    K = nbr.shape[0]
    n = np.full(K, init, np.int64)
    occ = np.zeros((K, S + 1), np.int64)
    esc = np.zeros(S + 1, np.int64)
    made = np.zeros(S + 1, np.int64)
    occ_t = np.zeros(S + 1)
    hl = np.zeros(cap + 1, np.int64)
    order = np.arange(K)
    for t in range(ticks):
        for c in drive_at:
            for _ in range(drive):
                if n[c] < cap:
                    n[c] += 1
        newocc = np.zeros((K, S + 1), np.int64)
        for k in range(K):
            for s in range(1, S + 1):
                for _ in range(occ[k, s]):
                    m = np.random.randint(0, 12)
                    j = nbr[k, m]
                    if j < 0:
                        if closed:
                            newocc[k, s] += 1
                        else:
                            if t >= rec_from:
                                esc[s] += 1
                    else:
                        newocc[j, s] += 1
        occ = newocc
        np.random.shuffle(order)
        for k in order:
            if absorb:
                for s in range(S, 0, -1):
                    while occ[k, s] > 0 and n[k] + s <= cap:
                        price = b0 * (1.0 + occ[k, s] - 1)
                        worst = cap / (cap - n[k] - s + 1)
                        if worst < price:
                            n[k] += s
                            occ[k, s] -= 1
                        else:
                            break
            if n[k] == 0:
                continue
            best_s, best_gain = 0, 0.0
            acc = 0.0
            for s in range(1, min(n[k], S) + 1):
                acc += hold(n[k], cap, s) - b0 * (1.0 + occ[k, s])
                if acc > best_gain:
                    best_gain, best_s = acc, s
            bj, bc = -1, 1e300
            for m in range(12):
                j = nbr[k, m]
                if j >= 0 and n[j] < cap:
                    c = cap / (cap - n[j]) + 1e-9 * np.random.random()
                    if c < bc:
                        bc, bj = c, j
            gain_nb = hold(n[k], cap, 1) - bc if bj >= 0 else -1.0
            if best_s > 0 and best_gain >= gain_nb:
                n[k] -= best_s
                occ[k, best_s] += 1
                if t >= rec_from:
                    made[best_s] += 1
            elif gain_nb > 0:
                n[k] -= 1
                n[bj] += 1
        if t >= rec_from:
            for s in range(S + 1):
                occ_t[s] += occ[:, s].sum()
            for k in range(K):
                hl[n[k]] += 1
    return n, occ, esc, made, occ_t, hl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--R", type=int, default=12)
    ap.add_argument("--cap", type=int, default=40)
    ap.add_argument("--S", type=int, default=16)
    ap.add_argument("--b0", type=float, default=1.1)
    ap.add_argument("--drive", type=int, default=0)
    ap.add_argument("--init", type=int, default=0)
    ap.add_argument("--closed", action="store_true")
    ap.add_argument("--noabsorb", action="store_true")
    ap.add_argument("--ticks", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    t0 = time.time()
    P, nbr = sheet(a.R)
    K = len(P)
    rr = np.hypot(P[:, 0], P[:, 1])
    drive_at = np.arange(K)
    rec_from = a.ticks // 2
    n, occ, esc, made, occ_t, hl = run(
        nbr,
        a.cap,
        a.S,
        a.b0,
        a.ticks,
        a.drive,
        drive_at,
        a.init,
        a.closed,
        a.seed,
        rec_from,
        not a.noabsorb,
    )
    span = a.ticks - rec_from
    E_lat = n.sum()
    E_box = sum(s * occ[:, s].sum() for s in range(a.S + 1))
    s = np.arange(a.S + 1)
    print(
        f"glow: {K} sites, cap {a.cap}, packet sizes 1-{a.S}, box price per unit {a.b0} x (1 + local packets of that size), packets "
        f"hop at random each tick, {'closed (edges reflect)' if a.closed else 'open (escape at edge)'}, absorb {not a.noabsorb}, drive "
        f"{a.drive}/site/tick, init {a.init}/site | lattice fill {n.mean() / a.cap:.3f}, box energy {E_box} vs lattice {E_lat} | {time.time() - t0:.1f}s"
    )
    if a.closed:
        o = occ_t / span / K
        print(
            "  box packets per site by size s=1..: "
            + " ".join(f"{x:.4f}" for x in o[1:])
        )
        mean_s = (s * occ_t).sum() / max(occ_t.sum(), 1)
        print(
            f"  mean packet size {mean_s:.2f}; energy-weighted spectrum peak at s {int(np.argmax(s * occ_t))}"
        )
    else:
        sp = s * esc
        print(
            "  escaping energy by packet size s=1..: "
            + " ".join(f"{x / max(sp.sum(), 1):.3f}" for x in sp[1:])
        )
        print(
            f"  escaping per tick {sp.sum() / span:.2f} (drive {a.drive * K}); energy-weighted peak at s {int(np.argmax(sp))}, mean s "
            f"{(s * esc).sum() / max(esc.sum(), 1):.2f}"
        )
    print(
        "  lattice content histogram (by 2): "
        + " ".join(
            f"{x:.3f}"
            for x in (np.add.reduceat(hl, np.arange(0, a.cap + 1, 2)) / hl.sum())
        )
    )


if __name__ == "__main__":
    main()
