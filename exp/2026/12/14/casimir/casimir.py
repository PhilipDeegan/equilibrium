import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "12/07/receiver"))
from bloch import HEX, cells

PLAQ = cells()


@dataclass
class WallBoundary:
    like: str = "conductor"

    def keeps_plaquette(self, inside):
        return any(inside) if self.like == "conductor" else all(inside)


def operator(N, kx, ky, lo, hi):
    nb = 8 * N
    rows = []
    for z in range(-2, N + 2):
        for a, b, c, d in PLAQ:
            e2 = (HEX[a] - HEX[b]) // 2
            ph = np.exp(1j * (kx * e2[0] + ky * e2[1]))
            legs = [(z, a, 1), (z + e2[2], b, -ph), (z + e2[2], c, ph), (z, d, -1)]
            inside = [0 <= zz < N for zz, _, _ in legs]
            if not any(inside):
                continue
            wall = lo if z + min(0, e2[2]) < N // 2 else hi
            if not wall.keeps_plaquette(inside):
                continue
            r = np.zeros(nb, complex)
            for (zz, h, w), ins in zip(legs, inside):
                if ins:
                    r[8 * zz + h] += w
            rows.append(r)
    return np.array(rows)


def energy(N, M, lo, hi):
    ks = 2 * np.pi * (np.arange(M) + 0.5) / M - np.pi
    tot = 0.0
    for kx in ks:
        for ky in ks:
            C = operator(N, kx, ky, lo, hi)
            w2 = np.linalg.eigvalsh(C.conj().T @ C)
            tot += 0.5 * np.sqrt(np.maximum(w2, 0)).sum()
    return tot / M**2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lo", default="conductor")
    ap.add_argument("--hi", default="conductor")
    ap.add_argument("--M", type=int, default=24)
    ap.add_argument("--Ns", default="4,5,6,7,8,9,10,11,12,14,16")
    a = ap.parse_args()
    lo, hi = WallBoundary(a.lo), WallBoundary(a.hi)
    Ns = [int(x) for x in a.Ns.split(",")]
    c = np.sqrt(1.5)
    t0 = time.time()
    E = {}
    for N in Ns:
        E[N] = energy(N, a.M, lo, hi)
        print(
            f"  N {N:3d}: zero-point sum per unit area {E[N]:.10f}  ({time.time() - t0:.0f}s)",
            flush=True,
        )
    N = np.array(Ns, float)
    e = np.array([E[n] for n in Ns])
    best = None
    for dl in np.linspace(-4, 4, 161):
        X = np.stack([N, np.ones_like(N), 1 / (N + dl) ** 3, 1 / (N + dl) ** 5], 1)
        coef, res, *_ = np.linalg.lstsq(X, e, rcond=None)
        r = ((X @ coef - e) ** 2).sum()
        if best is None or r < best[0]:
            best = (r, dl, coef)
    r, dl, coef = best
    ref = -np.pi**2 * c / 720
    print(
        f"walls {a.lo} | {a.hi}, in-plane grid {a.M}^2: E(N) = {coef[0]:.6f} N + {coef[1]:.6f} + C3/(N+{dl:.2f})^3 + C5/(N+..)^5"
    )
    print(
        f"  C3 = {coef[2]:+.6f}; ideal-conductor continuum -pi^2 c/720 = {ref:+.6f} (c = sqrt(3/2), unit floor per mode); ratio {coef[2] / ref:+.3f}; fit rms {np.sqrt(r / len(N)):.1e}"
    )


if __name__ == "__main__":
    main()
