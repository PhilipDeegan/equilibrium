import argparse
import sys
import time
from pathlib import Path

import numba as nb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clock import sheet


@nb.njit(cache=True)
def cost_in(n, cap, s):
    if n + s > cap:
        return 1e300
    return cap / (cap - n)


@nb.njit(cache=True)
def cost_hold(n, cap, s):
    return cap / (cap - n + s)


@nb.njit(cache=True)
def run(
    nbr,
    qb,
    capE,
    capL,
    capF,
    ticks,
    drive,
    pulse,
    gper,
    box_e,
    box_l,
    leak,
    seed,
    rec_from,
    every,
):
    np.random.seed(seed)
    K = len(qb)
    F = pulse
    e = np.zeros(K, np.int64)
    L = np.zeros(K, np.int64)
    ble = np.zeros(K)
    bll = np.zeros(K)
    phase = np.random.randint(0, gper, K)
    em_e = 0
    em_l = 0
    em_l_site = np.zeros(K, np.int64)
    he = np.zeros(64, np.int64)
    hl = np.zeros(capL + 1, np.int64)
    nser = ticks // every
    ser = np.zeros((nser, 3))
    order = np.arange(K)
    for t in range(ticks):
        F += drive
        if F > capF:
            F = capF
        np.random.shuffle(order)
        for k in order:
            if (t + phase[k]) % gper == 0:
                s = qb[k]
                if F >= s and cost_in(e[k], capE[k], s) < cost_hold(F, capF, s):
                    F -= s
                    e[k] += s
                elif (
                    e[k] >= s
                    and F + s <= capF
                    and cost_in(F, capF, s) < cost_hold(e[k], capE[k], s)
                ):
                    F += s
                    e[k] -= s
        for k in order:
            if e[k] > 0:
                hold = cost_hold(e[k], capE[k], 1)
                best, bc = -1, cost_in(L[k], capL, 1) + 1e-9 * np.random.random()
                best = k
                for m in range(12):
                    j = nbr[k, m]
                    if j >= 0:
                        c = cost_in(L[j], capL, 1) + 1e-9 * np.random.random()
                        if c < bc:
                            bc, best = c, j
                cbox = box_e * (1.0 + ble[k])
                if (
                    e[k] >= qb[k]
                    and cbox < bc
                    and cbox < cost_hold(e[k], capE[k], qb[k])
                ):
                    e[k] -= qb[k]
                    ble[k] += 1.0
                    if t >= rec_from:
                        em_e += qb[k]
                elif bc < hold:
                    e[k] -= 1
                    L[best] += 1
        for k in order:
            if L[k] > 0:
                hold = cost_hold(L[k], capL, 1)
                best, bc = -1, 1e300
                for m in range(12):
                    j = nbr[k, m]
                    if j >= 0:
                        c = cost_in(L[j], capL, 1) + 1e-9 * np.random.random()
                        if c < bc:
                            bc, best = c, j
                ce = cost_in(e[k], capE[k], 1) + 1e-9 * np.random.random()
                cbox = box_l * (1.0 + bll[k])
                if cbox < bc and cbox < ce and cbox < hold:
                    L[k] -= 1
                    bll[k] += 1.0
                    if t >= rec_from:
                        em_l += 1
                        em_l_site[k] += 1
                elif ce < bc and ce < hold:
                    L[k] -= 1
                    e[k] += 1
                elif bc < hold:
                    L[k] -= 1
                    L[best] += 1
        for k in range(K):
            ble[k] *= 1.0 - leak
            bll[k] *= 1.0 - leak
        if t % every == 0:
            i = t // every
            ser[i, 0] = F / capF
            ser[i, 1] = (e / capE).mean()
            ser[i, 2] = L.mean() / capL
        if t >= rec_from:
            for k in range(K):
                he[min(e[k], 63)] += 1
                hl[L[k]] += 1
    return em_e, em_l, em_l_site, he, hl, ser, F, e, L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--R", type=int, default=12)
    ap.add_argument("--capL", type=int, default=20)
    ap.add_argument("--qlo", type=int, default=3)
    ap.add_argument("--qhi", type=int, default=8)
    ap.add_argument("--drive", type=int, default=20)
    ap.add_argument("--pulse", type=int, default=0)
    ap.add_argument("--g", type=int, default=4)
    ap.add_argument("--boxe", type=float, default=1.2)
    ap.add_argument("--boxl", type=float, default=1.2)
    ap.add_argument("--leak", type=float, default=0.05)
    ap.add_argument("--ticks", type=int, default=40000)
    ap.add_argument("--every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    t0 = time.time()
    P, nbr = sheet(a.R)
    K = len(P)
    rng = np.random.default_rng(a.seed)
    qb = rng.integers(a.qlo, a.qhi + 1, K)
    capE = 4 * qb
    capF = 10 * K
    rec_from = a.ticks // 2 if a.pulse == 0 else 0
    em_e, em_l, site, he, hl, ser, F, e, L = run(
        nbr,
        qb,
        capE,
        a.capL,
        capF,
        a.ticks,
        a.drive,
        a.pulse,
        a.g,
        a.boxe,
        a.boxl,
        a.leak,
        a.seed,
        rec_from,
        a.every,
    )
    span = a.ticks - rec_from
    rr = np.hypot(P[:, 0], P[:, 1])
    rb = [0, 3, 6, 9, 13]
    print(
        f"metal: {K} sites (12 neighbours), free-electron pool cap {capF}, bound electrons quanta {a.qlo}-{a.qhi} (cap 4 q), lattice cap "
        f"{a.capL} (quantum 1), pool<->bound every {a.g} ticks (random phase), drive {a.drive}/tick into the pool, pulse {a.pulse}, "
        f"box costs: bound lines {a.boxe}, lattice IR {a.boxl} (x(1+local occupancy), leak {a.leak}) | {time.time() - t0:.1f}s"
    )
    tot = em_e + em_l
    if a.pulse == 0:
        print(
            f"  steady: emitted per tick {tot / span:.2f} (drive {a.drive}): bound-electron lines {em_e / max(tot, 1):.3f}, lattice IR "
            f"{em_l / max(tot, 1):.3f} | fills: pool {F / capF:.3f}, bound {(e / capE).mean():.3f}, lattice {L.mean() / a.capL:.3f}"
        )
        print(
            "  lattice fill by radius "
            + " ".join(
                f"{rb[i]}-{rb[i + 1]}:{L[(rr >= rb[i]) & (rr < rb[i + 1])].mean():.2f}"
                for i in range(4)
            )
            + " | IR emission per site by radius "
            + " ".join(
                f"{site[(rr >= rb[i]) & (rr < rb[i + 1])].mean() / span:.4f}"
                for i in range(4)
            )
        )
        print(
            "  lattice content histogram 0..cap: "
            + " ".join(f"{x:.3f}" for x in hl / hl.sum())
        )
        print(
            "  bound-electron content histogram 0..32: "
            + " ".join(f"{x:.3f}" for x in (he / he.sum())[:33])
        )
    else:
        idx = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, len(ser) - 1]
        print(
            "  pulse relaxation (tick: pool / bound / lattice fill): "
            + " | ".join(
                f"{i * a.every}: {ser[i, 0]:.3f}/{ser[i, 1]:.3f}/{ser[i, 2]:.3f}"
                for i in idx
                if i < len(ser)
            )
        )
        print(f"  emitted over run: lines {em_e}, IR {em_l} of pulse {a.pulse}")


if __name__ == "__main__":
    main()
