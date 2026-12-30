import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import integrate

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lifshitz import structure

C_LAT = np.sqrt(1.5)


@dataclass
class Population:
    kind: str
    strength: float
    rate: float = 0.0
    loss: float = 0.0

    def response(self, xi):
        if self.kind == "bound":
            return self.strength * self.rate**2 / (self.rate**2 + xi**2)
        if self.kind == "free":
            return self.strength**2 / (xi * (xi + self.loss))
        raise ValueError(self.kind)


@dataclass
class WallBoundary:
    like: str
    eps_bg: float = 1.0
    mu_bg: float = 1.0
    charges: list = field(default_factory=list)
    circulation: list = field(default_factory=list)

    def eps(self, xi):
        return self.eps_bg + sum(p.response(xi) for p in self.charges)

    def mu(self, xi):
        return self.mu_bg + sum(p.response(xi) for p in self.circulation)


KINDS = {
    "vacuum": WallBoundary("vacuum"),
    "const_glass": WallBoundary("const_glass", 4.0),
    "const_iron": WallBoundary("const_iron", 1.0, 100.0),
    "glass": WallBoundary("glass", 1.0, 1.0, [Population("bound", 3.0, 1.0)]),
    "metal": WallBoundary("metal", 1.0, 1.0, [Population("free", 1.0)]),
    "metal_drude": WallBoundary(
        "metal_drude", 1.0, 1.0, [Population("free", 1.0, loss=0.1)]
    ),
    "iron": WallBoundary(
        "iron", 1.0, 1.0, [Population("free", 1.0)], [Population("bound", 99.0, 0.05)]
    ),
    "iron_real": WallBoundary(
        "iron_real",
        1.0,
        1.0,
        [Population("free", 1.0)],
        [Population("bound", 99.0, 1e-5)],
    ),
    "iron_res": WallBoundary(
        "iron_res",
        1.0,
        1.0,
        [Population("free", 0.3)],
        [Population("bound", 9.0, 0.05)],
    ),
    "metal_slow": WallBoundary("metal_slow", 1.0, 1.0, [Population("free", 0.3)]),
}

T, WT = np.polynomial.legendre.leggauss(64)
T = 0.5 * (T + 1)
WT = 0.5 * WT
XI = T / (1 - T)
DXI = WT / (1 - T) ** 2


def pieces(N, W, layer):
    from types import SimpleNamespace

    layer = [SimpleNamespace(eps=1.0, mu=1.0)] * N
    C0, im, eps = structure(N, 0.0, 0.0, layer)
    Cx, _, _ = structure(N, np.pi / 2, 0.0, layer)
    Cy, _, _ = structure(N, 0.0, np.pi / 2, layer)
    ratio = lambda A: np.where(np.abs(C0) > 0, A / np.where(C0 == 0, 1, C0), 1)
    sx = np.rint(np.angle(ratio(Cx)) / (np.pi / 2)).astype(int)
    sy = np.rint(np.angle(ratio(Cy)) / (np.pi / 2)).astype(int)
    rows_z = np.array([np.argmax(np.abs(r) > 0) // 8 for r in C0])
    return C0.real, sx, sy, rows_z


def energy(d, W, M, lo, hi):
    N = W + d + W
    vac = KINDS["vacuum"]
    layer = [lo] * W + [vac] * d + [hi] * W
    C0, sx, sy, rz = pieces(N, W, layer)
    lay_of_bond = np.repeat(np.arange(N), 8)
    side_b = np.where(lay_of_bond < W, 0, np.where(lay_of_bond >= W + d, 2, 1))
    side_l = np.where(rz < W, 0, np.where(rz >= W + d, 2, 1))
    walls = [lo, vac, hi]
    ks = 2 * np.pi * (np.arange(M) + 0.5) / M - np.pi
    eps_x = np.array([[w.eps(x) for w in walls] for x in XI])
    imu_x = np.array([[1 / w.mu(x) for w in walls] for x in XI])
    tot = 0.0
    for kx in ks:
        for ky in ks:
            C = C0 * np.exp(1j * (kx * sx + ky * sy))
            Ks = [C[side_l == s].conj().T @ C[side_l == s] for s in range(3)]
            for x, dx, e, im in zip(XI, DXI, eps_x, imu_x):
                K = im[0] * Ks[0] + im[1] * Ks[1] + im[2] * Ks[2]
                Dm = 1 / np.sqrt(e[side_b])
                A = np.eye(len(Dm)) + (Dm[:, None] * K * Dm[None, :]) / x**2
                L = np.linalg.cholesky(A)
                tot += dx * 2 * np.log(np.diag(L).real).sum()
    return tot / (2 * np.pi) / M**2


def lifshitz(d, w1, w2):
    def f(k, xi):
        kap = np.sqrt(k * k + xi * xi / C_LAT**2)
        out = 0.0
        for a, b in ((w1, w2),):
            r = []
            for w in (a, b):
                e, m = w.eps(xi), w.mu(xi)
                km = np.sqrt(k * k + e * m * xi * xi / C_LAT**2)
                r.append(
                    ((e * kap - km) / (e * kap + km), (m * kap - km) / (m * kap + km))
                )
            ex = np.exp(-2 * kap * d)
            out += np.log1p(-r[0][0] * r[1][0] * ex) + np.log1p(-r[0][1] * r[1][1] * ex)
        return k * out

    val, _ = integrate.dblquad(
        lambda k, xi: f(k, xi), 1e-9, 60 * C_LAT / d, 0, 60 / d, epsabs=1e-13
    )
    return val / (4 * np.pi**2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lo", default="metal")
    ap.add_argument("--hi", default="metal")
    ap.add_argument("--W", type=int, default=12)
    ap.add_argument("--M", type=int, default=48)
    ap.add_argument("--ds", default="5,6,7,8,9,10,11")
    a = ap.parse_args()
    lo, hi = KINDS[a.lo], KINDS[a.hi]
    ds = [int(x) for x in a.ds.split(",")]
    print(
        f"charge-profile walls {a.lo} | {a.hi} (W {a.W}, conductor beyond, M {a.M}^2, imaginary-frequency sum, 64 nodes)",
        flush=True,
    )
    t0 = time.time()
    E, L = {}, {}
    for d in ds:
        E[d] = energy(d, a.W, a.M, lo, hi)
        L[d] = lifshitz(d, lo, hi)
        print(
            f"  gap {d:3d}: lattice {E[d]:.10f}   continuum Lifshitz {L[d]:+.3e}  ({time.time() - t0:.0f}s)",
            flush=True,
        )
    ref = np.pi**2 * C_LAT / 720
    print(
        "  local second differences x d^5/12 / (pi^2 c/720): lattice vs continuum (same estimator)"
    )
    for d in ds:
        if d - 1 in E and d + 1 in E:
            dl = (E[d + 1] - 2 * E[d] + E[d - 1]) * d**5 / 12 / ref
            dc = (L[d + 1] - 2 * L[d] + L[d - 1]) * d**5 / 12 / ref
            print(
                f"    gap {d:3d}: lattice {dl:+.4f}   continuum {dc:+.4f}", flush=True
            )


if __name__ == "__main__":
    main()
