import argparse
import time

import numpy as np

from beam import modes
from model import PairGauge


def packet(m, lam, x0, direction, hand, sig, a, M2):
    n = m.n
    kc = np.array([direction * 2 * np.pi / lam, 0, 0])
    uz, uy, w0, k = modes(kc)
    w = np.sqrt(w0**2 + M2)
    u = (uy + 1j * hand * uz) / np.sqrt(2)
    pos = m.i.astype(float)
    ph = np.exp(1j * (2 * pos @ (kc / 2)))
    dx = (pos[:, 0] - x0 + n / 2) % n - n / 2
    r2 = dx**2 + (pos[:, 1] - n / 2) ** 2 + (pos[:, 2] - n / 2) ** 2
    env = np.exp(-r2 / (2 * sig**2))
    Z = ((ph * env)[:, None] * u[None, :]).ravel()
    Z /= np.abs(Z).max()
    return a * Z.real, a * (-1j * w * Z).real


def vortex_count(m, psi, A, Cc):
    th = np.angle(psi)
    d = th[m.od] - th[m.ev] - m.q * A
    d = (d + np.pi) % (2 * np.pi) - np.pi
    wind = Cc @ d
    return np.count_nonzero(np.abs(np.rint(wind / (2 * np.pi))) > 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--lam", type=float, default=8)
    ap.add_argument("--sig", type=float, default=4)
    ap.add_argument("--q", type=float, default=0.3)
    ap.add_argument("--n0", type=float, default=0.2)
    ap.add_argument("--g", type=float, default=1.0)
    ap.add_argument("--amps", type=float, nargs="+", default=[1, 2, 4, 6, 8, 12])
    ap.add_argument("--modes", nargs="+", default=["single", "same", "opposite"])
    ap.add_argument("--tend", type=float, default=30)
    ap.add_argument("--dt", type=float, default=0.02)
    ap.add_argument("--s", type=float, default=1.0)
    a = ap.parse_args()
    t0 = time.time()
    S = a.s
    kap = S
    a.lam, a.sig, a.g, a.q, a.tend, a.dt = (
        a.lam * S,
        a.sig * S,
        a.g / S,
        a.q * S**-1.5,
        a.tend * S,
        a.dt / S,
    )
    off = 9 * S
    m = PairGauge(a.n, kappa=kap, g=a.g, n0=a.n0, q=a.q)
    Cc = m.C
    M2 = 2 * kap * a.q**2 * a.n0
    xi = np.sqrt(kap / (a.g * a.n0))
    print(
        f"photon collision in a weak pair background (stand-in context): n {a.n}, q {a.q}, n0 {a.n0}, g {a.g} "
        f"(xi {xi:.2f}, light gap M {np.sqrt(M2):.3f}); circular packets lambda {a.lam}, sigma {a.sig}, start at "
        f"refinement s {S} (kappa {kap}, amplitude x s^0.5, times x s); x = n/2 -+ {off:.1f} moving +-x. 'vortex plaquettes' = plaquettes the pair phase winds around (gauge invariant)",
        flush=True,
    )
    for mode in a.modes:
        for amp in a.amps:
            A1, E1 = packet(m, a.lam, a.n / 2 - off, 1, 1, a.sig, amp * S**0.5, M2)
            if mode == "single":
                A, E = A1, E1
            else:
                A2, E2 = packet(
                    m,
                    a.lam,
                    a.n / 2 + off,
                    -1,
                    1 if mode == "same" else -1,
                    a.sig,
                    amp * S**0.5,
                    M2,
                )
                A, E = A1 + A2, E1 + E2
            psi = np.sqrt(a.n0) * np.ones(2 * m.N, complex)
            H0 = m.energy(A, E, psi)
            counts = []
            for s in range(int(a.tend / a.dt) + 1):
                if s % int(2.5 * S / a.dt) == 0:
                    counts.append(vortex_count(m, psi, A, Cc))
                A, E, psi = m.step(A, E, psi, a.dt)
            dens = np.abs(psi) ** 2
            print(
                f"  {mode:8s} amp {amp:5.1f}: vortex plaquettes every 2.5: {counts} | final min density "
                f"{dens.min() / a.n0:.2f} n0 | energy drift {(m.energy(A, E, psi) - H0) / H0:+.1e} | "
                f"{time.time() - t0:.0f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
