import argparse
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=float, default=1.0)
    ap.add_argument("--rc", type=float, default=40.0)
    ap.add_argument("--w", type=float, default=4.0)
    ap.add_argument("--K", type=float, default=1.0)
    ap.add_argument("--m", type=float, default=2.0)
    ap.add_argument("--ell", type=int, default=16)
    ap.add_argument("--box", type=float, default=150.0)
    ap.add_argument("--T", type=float, default=6000.0)
    ap.add_argument("--every", type=float, default=500.0)
    a = ap.parse_args()
    t0 = time.time()
    h = a.h
    N = int(round(2 * a.box / h))
    g = (np.arange(N) - N / 2 + 0.5) * h
    X, Y = np.meshgrid(g, g, indexing="ij")
    r = np.hypot(X, Y)
    phi = np.arctan2(Y, X)
    n = (
        1
        + a.K * 0.5 * (1 - np.tanh((r - a.rc) / a.w))
        + 2 * a.m / np.sqrt(r**2 + a.rc**2)
    )
    rr = np.linspace(1, a.box * 0.7, 4000)
    nr = (
        1
        + a.K * 0.5 * (1 - np.tanh((rr - a.rc) / a.w))
        + 2 * a.m / np.sqrt(rr**2 + a.rc**2)
    ) * rr
    d = np.diff(nr)
    imax = np.nonzero((d[:-1] > 0) & (d[1:] <= 0))[0]
    imin = np.nonzero((d[:-1] < 0) & (d[1:] >= 0))[0]
    well = (
        f"n*r max {nr[imax[0]]:.1f} at r {rr[imax[0]]:.1f}, min {nr[imin[0]]:.1f} at r {rr[imin[0]]:.1f}"
        if len(imax) and len(imin)
        else "n*r monotonic (no trap)"
    )
    k = a.ell / (nr[imax[0]] if len(imax) else a.rc)
    r0 = rr[imax[0]] - 2 * np.pi / (k * (1 + a.K)) / 2 if len(imax) else a.rc
    dt = 0.5 * h
    sp = a.box - 20
    damp = np.exp(-np.clip((r - sp) / 20, 0, 1) ** 2 * 0.05 * dt / 0.5)
    Ez = np.exp(-0.5 * ((r - r0) / (np.pi / (k * (1 + a.K)))) ** 2) * np.cos(
        a.ell * phi
    )
    Hx = np.zeros_like(Ez)
    Hy = np.zeros_like(Ez)
    eps = mu = n
    inside = r < a.rc + 3 * a.w
    energy = lambda: 0.5 * (eps * Ez**2 + mu * (Hx**2 + Hy**2))
    E0 = (energy() * h * h).sum()
    print(
        f"gallery: 2D TM field, matched medium eps = mu = n(r) = 1 + {a.K} (core r < {a.rc}, edge width {a.w}) + 2 m / sqrt(r^2 + rc^2) "
        f"(m {a.m}); {well}; mode ell {a.ell} (k ~ {k:.3f}, launched at r {r0:.1f}); grid h {h} ({N}^2), dt {dt}; held = energy within "
        f"r < {a.rc + 3 * a.w:g}",
        flush=True,
    )
    rec = []
    steps = int(a.T / dt)
    ev = int(a.every / dt)
    probe = (np.argmin(np.abs(g - r0)), N // 2)
    sig = []
    for s in range(steps + 1):
        if s % ev == 0:
            e = energy() * h * h
            held = e[inside].sum() / E0
            rec.append((s * dt, held))
            print(
                f"  t {s * dt:7.0f}: held {held:.6f} | total {e.sum() / E0:.6f} | {time.time() - t0:.0f}s",
                flush=True,
            )
        Hx -= dt / mu * (np.roll(Ez, -1, 1) - Ez) / h
        Hy += dt / mu * (np.roll(Ez, -1, 0) - Ez) / h
        Ez += dt / eps * ((Hy - np.roll(Hy, 1, 0)) - (Hx - np.roll(Hx, 1, 1))) / h
        Ez *= damp
        Hx *= damp
        Hy *= damp
        sig.append(Ez[probe])
    tt = np.array([x[0] for x in rec])
    hh = np.array([x[1] for x in rec])
    late = tt >= tt[-1] / 2
    if (hh[late] > 0).all():
        sl = np.polyfit(tt[late], np.log(hh[late]), 1)[0]
        print(
            f"  late leak rate {-sl:.3e} per unit time (held e-fold {1 / max(-sl, 1e-30):.3e})"
        )
    S = (
        np.abs(
            np.fft.rfft(
                np.array(sig[len(sig) // 2 :]) * np.hanning(len(sig) - len(sig) // 2)
            )
        )
        ** 2
    )
    f = 2 * np.pi * np.fft.rfftfreq(len(sig) - len(sig) // 2, dt)
    print(
        f"  probe frequency {f[np.argmax(S)]:.4f} (launch k/n_core estimate {k / 1:.4f} x c/n)"
    )


if __name__ == "__main__":
    main()
