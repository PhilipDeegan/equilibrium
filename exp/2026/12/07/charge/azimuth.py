import numpy as np

from big_antenna import HEX, build

n, sponge, dt = 64, 12, 0.25
C, r = build(n)
CT = C.T.tocsr()
c = n // 2
pos = r.astype(float) / 2 - c
rb = np.repeat(pos, 8, axis=0) + np.tile(np.array(HEX, float) / 4, (n**3, 1))
de = np.min(np.minimum(rb + c, c - rb), axis=1)
pp = np.tile(pos, (24, 1))
dp = np.min(np.minimum(pp + c, c - pp), axis=1)
db = np.exp(-0.5 * np.clip((sponge - de) / sponge, 0, 1) ** 2 * dt)
dpl = np.exp(-0.5 * np.clip((sponge - dp) / sponge, 0, 1) ** 2 * dt)
e0 = (c * n + c) * n + c
import sys

H = [tuple(h) for h in HEX]
hop = np.zeros(C.shape[1])
paths = (
    [((1, 1, 1), (1, 1, -1))]
    if "--sym" not in sys.argv
    else [((sx, sy, 1), (sx, sy, -1)) for sx in (-1, 1) for sy in (-1, 1)]
)
for a, b in paths:
    hop[e0 * 8 + H.index(a)] -= 1 / len(paths)
    hop[(e0 + 1) * 8 + H.index(b)] += 1 / len(paths)
print(
    "source:",
    "4 symmetric paths" if len(paths) > 1 else "1 path via (1,1,1)",
    flush=True,
)
X, Y = np.meshgrid(np.arange(n) - c, np.arange(n) - c, indexing="ij")
R = np.hypot(X, Y)
phi = np.degrees(np.arctan2(Y, X)) % 90
for T in (6.0, 12.0):
    w = 2 * np.pi / T
    E = np.zeros(C.shape[1])
    B = np.zeros(C.shape[0])
    tend = 10 * T
    acc = np.zeros(C.shape[1])
    k = 0
    for s in range(int(tend / dt)):
        t = s * dt
        E -= dt * w * np.cos(w * t) * hop
        B -= dt * (C @ E)
        E += dt * (CT @ B)
        E *= db
        B *= dpl
        if t > tend - 2 * T:
            acc += E**2
            k += 1
    m = (acc / k).reshape(n**3, 8).sum(1).reshape(n, n, n)[:, :, c]
    ring = (R >= 10) & (R < 18)
    sel = lambda lo, hi: m[ring & (phi >= lo) & (phi < hi)].mean()
    a100 = 0.5 * (sel(0, 10) + sel(80, 90))
    a110 = sel(35, 55)
    print(
        f"T {T:.0f} (lambda {1.2247 * T:.1f} cells): equatorial plane (x-y, isotropic for a z dipole), ring 10-18 "
        f"cells: E^2 near [100] {a100:.3e}, near [110] {a110:.3e}, ratio {a110 / a100:.3f}",
        flush=True,
    )
