import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import integrate

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "12/07/receiver"))
from bloch import HEX, cells

PLAQ = cells()


@dataclass
class WallBoundary:
    like: str = "glass"
    eps: float = 1.0
    mu: float = 1.0


KINDS = {
    "vacuum": WallBoundary("vacuum", 1, 1),
    "glass": WallBoundary("glass", 4, 1),
    "glass10": WallBoundary("glass10", 10, 1),
    "dense": WallBoundary("dense", 100, 1),
    "iron": WallBoundary("iron", 1, 100),
    "ferrite": WallBoundary("ferrite", 1, 10),
}


def structure(N, kx, ky, layer):
    nb = 8 * N
    rows, inv_mu = [], []
    for z in range(-2, N + 2):
        for a, b, c, d in PLAQ:
            e2 = (HEX[a] - HEX[b]) // 2
            ph = np.exp(1j * (kx * e2[0] + ky * e2[1]))
            legs = [(z, a, 1), (z + e2[2], b, -ph), (z + e2[2], c, ph), (z, d, -1)]
            inside = [0 <= zz < N for zz, _, _ in legs]
            if not any(inside):
                continue
            r = np.zeros(nb, complex)
            for (zz, h, w), ins in zip(legs, inside):
                if ins:
                    r[8 * zz + h] += w
            rows.append(r)
            zc = min(max(z + min(0, e2[2]), 0), N - 1)
            inv_mu.append(1 / layer[zc].mu)
    eps = np.repeat([layer[z].eps for z in range(N)], 8)
    return np.array(rows), np.array(inv_mu), eps


def energy(d, W, M, lo, hi, twist=None):
    N = W + d + W
    layer = [lo] * W + [KINDS["vacuum"]] * d + [hi] * W
    C0, im, eps = structure(N, 0.0, 0.0, layer)
    Cx, _, _ = structure(N, np.pi / 2, 0.0, layer)
    Cy, _, _ = structure(N, 0.0, np.pi / 2, layer)
    sx = np.rint(
        np.angle(np.where(np.abs(C0) > 0, Cx / np.where(C0 == 0, 1, C0), 1))
        / (np.pi / 2)
    ).astype(int)
    sy = np.rint(
        np.angle(np.where(np.abs(C0) > 0, Cy / np.where(C0 == 0, 1, C0), 1))
        / (np.pi / 2)
    ).astype(int)
    s = 1 / np.sqrt(eps)
    B = C0.real * s[None, :]
    sq = np.sqrt(im)[:, None]
    off = (
        (0.5, 0.5)
        if twist is None
        else tuple(np.random.default_rng(twist).uniform(0, 1, 2))
    )
    kxs = 2 * np.pi * (np.arange(M) + off[0]) / M - np.pi
    kys = 2 * np.pi * (np.arange(M) + off[1]) / M - np.pi
    tot = 0.0
    for kx in kxs:
        for ky in kys:
            C = sq * B * np.exp(1j * (kx * sx + ky * sy))
            tot += (
                0.5 * np.sqrt(np.maximum(np.linalg.eigvalsh(C.conj().T @ C), 0)).sum()
            )
    return tot / M**2


def lifshitz_ratio(w1, w2):
    def rr(w, k, xi):
        kap = np.sqrt(k * k + xi * xi)
        km = np.sqrt(k * k + w.eps * w.mu * xi * xi)
        return (w.eps * kap - km) / (w.eps * kap + km), (w.mu * kap - km) / (
            w.mu * kap + km
        )

    def f(k, xi):
        kap = np.sqrt(k * k + xi * xi)
        a1, b1 = rr(w1, k, xi)
        a2, b2 = rr(w2, k, xi)
        e = np.exp(-2 * kap)
        return k * (np.log1p(-a1 * a2 * e) + np.log1p(-b1 * b2 * e))

    val, _ = integrate.dblquad(lambda k, xi: f(k, xi), 0, 40, 0, 40, epsabs=1e-11)
    return val / (4 * np.pi**2) / (-np.pi**2 / 720)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lo", default="glass")
    ap.add_argument("--hi", default="glass")
    ap.add_argument("--W", type=int, default=16)
    ap.add_argument("--M", type=int, default=64)
    ap.add_argument("--ds", default="4,5,6,7,8,9,10,11,12")
    ap.add_argument("--twist", type=int, default=-1)
    a = ap.parse_args()
    lo, hi = KINDS[a.lo], KINDS[a.hi]
    ds = [int(x) for x in a.ds.split(",")]
    eta = lifshitz_ratio(lo, hi)
    print(
        f"walls {lo} | {hi}, wall thickness {a.W} cells, conductor beyond, in-plane grid {a.M}^2; continuum Lifshitz (constant eps, mu, "
        f"half-spaces) / ideal conductors = {eta:+.4f}",
        flush=True,
    )
    t0 = time.time()
    E = {}
    for d in ds:
        E[d] = energy(d, a.W, a.M, lo, hi, None if a.twist < 0 else a.twist)
        print(
            f"  gap {d:3d}: zero-point sum per unit area {E[d]:.10f}  ({time.time() - t0:.0f}s)",
            flush=True,
        )
    ref = np.pi**2 * np.sqrt(1.5) / 720
    print(
        "  local coefficient from second differences, / (pi^2 c/720) (ideal conductors -1, repulsion > 0):"
    )
    for d in ds:
        if d - 1 in E and d + 1 in E:
            d2 = E[d + 1] - 2 * E[d] + E[d - 1]
            print(
                f"    gap {d:3d}: {d2 * d**5 / 12 / ref:+.4f}   (Lifshitz {-eta:+.4f})",
                flush=True,
            )


if __name__ == "__main__":
    main()
