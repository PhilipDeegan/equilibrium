import sys
import time

import numpy as np

from big_antenna import HEX
from ops import lattice

nc, sep, scale, tend = (
    int(sys.argv[1]),
    float(sys.argv[2]),
    int(sys.argv[3]),
    float(sys.argv[4]),
)
n = nc * scale
dt = 0.05
t0 = time.time()
C, G, i = lattice(n)
CT = C.T.tocsr()
N = n**3
H = np.array(HEX, float)
c = n / 2
off = np.array([0.31, 0.27, 0.13]) * scale
p1 = np.array([c, c, c - sep * scale / 2]) + off
p2 = np.array([c, c, c + sep * scale / 2]) + off


def Apot(x):
    out = np.zeros_like(x)
    for p, s in ((p1, -1), (p2, 1)):
        d = x - p
        r = np.linalg.norm(d, axis=1)
        rho2 = d[:, 0] ** 2 + d[:, 1] ** 2 + 1e-12
        fac = 0.5 * (1 + s * d[:, 2] / r) / rho2
        out[:, 0] += -d[:, 1] * fac
        out[:, 1] += d[:, 0] * fac
    return out


x0 = np.repeat(i.astype(float), 8, axis=0)
dx = np.tile(H / 2, (N, 1))
A = np.zeros(8 * N)
for t in (np.arange(64) + 0.5) / 64:
    A += (Apot(x0 + t * dx) * dx).sum(1) / 64
E = np.zeros(8 * N)
pos = i.astype(float)


def emap():
    fw = (C @ A + np.pi) % (2 * np.pi) - np.pi
    return 0.5 * (E.reshape(N, 8) ** 2).sum(1) + (1 - np.cos(fw)).reshape(24, N).sum(0)


e = emap()
d1 = np.linalg.norm(pos - p1, axis=1) / scale
print(
    f"coarse box {nc}, refinement x{scale} ({n}^3), separation {sep} coarse cells; setup {time.time() - t0:.0f}s; "
    f"total energy {e.sum():.2f} (lattice units)",
    flush=True,
)
print(
    "  energy fraction within R coarse cells of p1 (of half total): "
    + "  ".join(
        f"R {R}: {e[d1 <= R].sum() / (e.sum() / 2):.3f}" for R in (0.5, 1, 2, 3)
    ),
    flush=True,
)
steps_per = int(round(scale / dt))
for s in range(int(tend * scale / dt) + 1):
    if s % (5 * steps_per) == 0:
        e = emap()
        fr = e[d1 <= 2].sum() / e.sum()
        hot = pos[np.argsort(e)[-2:], 2] / scale
        print(
            f"  t {s * dt / scale:6.1f} coarse ticks: within 2 coarse cells of p1 {fr:.3f}; hot z {np.round(np.sort(hot), 1)}; "
            f"peak/mean {e.max() / e.mean():.0f}; {time.time() - t0:.0f}s",
            flush=True,
        )
    E -= 0.5 * dt * (CT @ np.sin(C @ A))
    A += dt * E
    E -= 0.5 * dt * (CT @ np.sin(C @ A))
