import argparse
import time

import numpy as np

from beam import modes
from collide import vortex_count
from model import PairGauge


def packet(m, mvec, centre, hand, sig, a, M2):
    n = m.n
    kc = 2 * np.pi / n * np.array(mvec, float)
    uz, uy, w0, k = modes(kc)
    w = np.sqrt(w0**2 + M2)
    u = (uy + 1j * hand * uz) / np.sqrt(2)
    pos = m.i.astype(float)
    ph = np.exp(1j * (2 * pos @ (kc / 2)))
    d = (pos - centre + n / 2) % n - n / 2
    env = np.exp(-(d**2).sum(1) / (2 * sig**2))
    Z = ((ph * env)[:, None] * u[None, :]).ravel()
    Z /= np.abs(Z).max()
    return a * Z.real, a * (-1j * w * Z).real


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument(
        "--pairs", nargs="+", default=["4,0", "4,1", "4,2", "3,3", "2,3", "1,4"]
    )
    ap.add_argument(
        "--amps", type=float, nargs="+", default=[1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0]
    )
    ap.add_argument("--sig", type=float, default=4)
    ap.add_argument("--q", type=float, default=0.3)
    ap.add_argument("--n0", type=float, default=0.2)
    ap.add_argument("--g", type=float, default=1.0)
    ap.add_argument("--tend", type=float, default=30)
    ap.add_argument("--dt", type=float, default=0.02)
    a = ap.parse_args()
    t0 = time.time()
    m = PairGauge(a.n, kappa=1.0, g=a.g, n0=a.n0, q=a.q)
    M2 = 2 * a.q**2 * a.n0
    c = np.full(3, a.n / 2)
    print(
        f"angle scan: packet 1 wavevector (m1, m2, 0) x 2pi/n, packet 2 mirrored (-m1, m2, 0); opposite rotation "
        f"senses; both start 9 cells back along their own direction and meet at the centre; n {a.n}, q {a.q}, "
        f"n0 {a.n0}, g {a.g}. threshold = first amplitude with any loop plaquette",
        flush=True,
    )
    for pr in a.pairs:
        m1, m2 = (int(x) for x in pr.split(","))
        v1 = np.array([m1, m2, 0.0])
        v2 = np.array([-m1, m2, 0.0])
        th = np.degrees(np.arccos(v1 @ v2 / (v1 @ v1)))
        lam = a.n / np.linalg.norm(v1)
        res = {}
        for kind in ("single", "collision"):
            thr = None
            for amp in a.amps:
                A, E = packet(m, v1, c - 9 * v1 / np.linalg.norm(v1), 1, a.sig, amp, M2)
                if kind == "collision":
                    A2, E2 = packet(
                        m, v2, c - 9 * v2 / np.linalg.norm(v2), -1, a.sig, amp, M2
                    )
                    A, E = A + A2, E + E2
                psi = np.sqrt(a.n0) * np.ones(2 * m.N, complex)
                hit = 0
                for s in range(int(a.tend / a.dt) + 1):
                    if s % int(2.5 / a.dt) == 0:
                        hit = max(hit, vortex_count(m, psi, A, m.C))
                        if hit:
                            break
                    A, E, psi = m.step(A, E, psi, a.dt)
                if hit:
                    thr = amp
                    break
            res[kind] = thr
        ratio = (
            res["collision"] / res["single"]
            if res["collision"] and res["single"]
            else float("nan")
        )
        print(
            f"  ({m1},{m2}): collision angle {th:5.1f} deg, lambda {lam:.2f}, 1 - cos {1 - np.cos(np.radians(th)):.2f}: "
            f"threshold single {res['single']}, collision {res['collision']}, ratio {ratio:.3f} | "
            f"{time.time() - t0:.0f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
