import argparse
import time

import numpy as np

from flips import HEX, Lattice
from leapfrog import incidence


def bond(lat, e, o):
    d = int(np.flatnonzero(lat.onb[e] == o)[0])
    return e * 8 + d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--dt", type=float, default=0.25)
    ap.add_argument("--tend", type=float, default=240)
    args = ap.parse_args()
    t0 = time.time()
    lat = Lattice(args.n, 0)
    C = incidence(lat)
    CT = C.T.tocsr()
    c = args.n // 2
    e0 = lat.eidx(np.array([2 * c, 2 * c, 2 * c]))
    a, b = (1, 1, 1), (1, 1, -1)
    o = lat.oidx(np.array([2 * c, 2 * c, 2 * c]) + np.array(a))
    e1 = lat.eidx(np.array([2 * c, 2 * c, 2 * c]) + np.array(a) - np.array(b))
    hop = np.zeros(C.shape[1])
    hop[bond(lat, e0, o)] = -1.0
    hop[bond(lat, e1, o)] = +1.0
    src = np.array([2 * c, 2 * c, 2 * c + 1], float)
    pos_b = np.repeat(lat.ev.astype(float), 8, axis=0) + np.tile(
        np.array(HEX, float) / 2, (lat.m, 1)
    )
    rel = pos_b - src
    rel = (rel + args.n) % (2 * args.n) - args.n
    r = np.linalg.norm(rel, axis=1) / 2
    cos_t = np.abs(rel[:, 2]) / np.maximum(np.linalg.norm(rel, axis=1), 1e-9)
    shell = (r >= 7) & (r < 12)
    polar = shell & (cos_t > 0.8)
    equat = shell & (cos_t < 0.3)
    probe = int(np.flatnonzero(equat)[0])
    print(
        f"box {args.n}^3 even cells, periodic; smooth dipole: the pair hop (even cell's pair between two odd neighbours, z, 1 cell) "
        f"done fractionally, p(t) = sin(2 pi t / T) (coarse average of many hops); field energy E^2 on bonds 7-12 cells away; "
        f"{time.time() - t0:.0f}s",
        flush=True,
    )
    rows = []
    for T in (None, 6.0, 8.0, 12.0, 16.0, 24.0, 64.0):
        E = np.zeros(C.shape[1])
        B = np.zeros(C.shape[0])
        steps = int(args.tend / args.dt)
        state = 0
        ser, en_shell = [], []
        for s in range(steps):
            t = s * args.dt
            if T is not None:
                w = 2 * np.pi / T
                E -= args.dt * w * np.cos(w * t) * hop
            B -= args.dt * (C @ E)
            E += args.dt * (CT @ B)
            if s % 4 == 0:
                en_shell.append(
                    (
                        t,
                        (E[shell] ** 2).sum(),
                        (E[polar] ** 2).mean(),
                        (E[equat] ** 2).mean(),
                    )
                )
                ser.append(E[probe])
        en = np.array(en_shell)
        late = en[:, 0] > args.tend / 2
        P = en[late, 1].mean()
        pe = en[late, 3].mean() / max(en[late, 2].mean(), 1e-30)
        x = np.array(ser)[len(ser) // 2 :]
        x = x - x.mean()
        f = np.fft.rfftfreq(len(x), 4 * args.dt)
        sp = np.abs(np.fft.rfft(x)) ** 2
        fpk = f[1:][np.argmax(sp[1:])]
        rows.append((T, P))
        print(
            f"  cycle period {T if T else 'none (static, never created)':>5}: shell energy (late mean) {P:.3e}, "
            f"equator/pole energy per bond {pe:.2f}, shell field peak frequency {fpk:.4f} "
            f"(drive {1 / T if T else 0:.4f}); {time.time() - t0:.0f}s",
            flush=True,
        )
    floor = rows[-1][1]
    Ts = np.array([T for T, P in rows if T and T < 30])
    Ps = np.array([P - floor for T, P in rows if T and T < 30])
    print(
        f"radiated part = shell energy minus the T 64 (quasi-static) value {floor:.3e}: "
        + " ".join(f"T{T:.0f}:{P:.2e}" for T, P in zip(Ts, Ps)),
        flush=True,
    )
    slope = np.polyfit(np.log(Ts), np.log(Ps), 1)[0]
    print(
        f"shell energy vs cycle period: power law T^{slope:.2f} (Larmor at fixed dipole size: T^-4)",
        flush=True,
    )


if __name__ == "__main__":
    main()
