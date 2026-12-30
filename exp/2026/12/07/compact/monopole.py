import sys

import numpy as np

from big_antenna import HEX
from ops import lattice

n = int(sys.argv[1]) if len(sys.argv) > 1 else 24
sep = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
dt = 0.05
C, G, i = lattice(n)
CT = C.T.tocsr()
N = n**3
H = np.array(HEX, float)
c = n / 2
p1 = np.array([c + 0.31, c + 0.27, c - sep / 2 + 0.13])
p2 = np.array([c + 0.31, c + 0.27, c + sep / 2 + 0.13])


def Apot(x):
    out = np.zeros_like(x)
    for p, s, sgn in ((p1, -1, 1), (p2, 1, -1)):
        d = x - p
        d -= n * np.rint(d / n) * 0
        r = np.linalg.norm(d, axis=1)
        rho2 = d[:, 0] ** 2 + d[:, 1] ** 2 + 1e-12
        cos = d[:, 2] / r
        fac = 0.5 * (1 + s * cos) / rho2 * sgn * s * -1
        out[:, 0] += -d[:, 1] * fac
        out[:, 1] += d[:, 0] * fac
    return out


x0 = np.repeat(i.astype(float), 8, axis=0)
dx = np.tile(H / 2, (N, 1))
A = np.zeros(8 * N)
for t in (np.arange(64) + 0.5) / 64:
    A += (Apot(x0 + t * dx) * dx).sum(1) / 64
F = C @ A
fw = (F + np.pi) % (2 * np.pi) - np.pi
print(
    f"monopole pair (flux 2 pi each, Dirac string between them, invisible: wraps to 0 mod 2 pi) in {n}^3, separation "
    f"{sep}; |F| > pi on {np.count_nonzero(np.abs(F) > np.pi)} plaquettes (the string), max wrapped |F| {np.abs(fw).max():.2f}",
    flush=True,
)
E = np.zeros(8 * N)


def energy_map():
    fw = (C @ A + np.pi) % (2 * np.pi) - np.pi
    return 0.5 * (E.reshape(N, 8) ** 2).sum(1) + (1 - np.cos(fw)).reshape(24, N).sum(0)


e0 = energy_map()
H0 = e0.sum()
pos = i.astype(float)
zc = pos[:, 2]
near = lambda p, R: (np.linalg.norm(pos - p, axis=1) <= R)
print(
    "  time | total energy | energy within 2 cells of p1, p2 | top-2 hot sites (z) | peak/mean",
    flush=True,
)
P = float(sys.argv[3]) if len(sys.argv) > 3 else 120.0
for s in range(int(P / dt) + 1):
    if s % int(10 / dt) == 0:
        e = energy_map()
        hot = np.argsort(e)[-2:]
        print(
            f"  {s * dt:5.0f} | {e.sum():.3f} | {e[near(p1, 2)].sum() / e.sum():.3f} {e[near(p2, 2)].sum() / e.sum():.3f} | "
            f"{sorted(zc[hot])} | {e.max() / e.mean():.1f}",
            flush=True,
        )
    E -= 0.5 * dt * (CT @ np.sin(C @ A))
    A += dt * E
    E -= 0.5 * dt * (CT @ np.sin(C @ A))
