import sys

import numpy as np

from big_antenna import HEX, build

n, sponge, dt = 48, 12, 0.1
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
H = [tuple(h) for h in HEX]
e0 = (c * n + c) * n + c
hop = np.zeros(C.shape[1])
for sx in (-1, 1):
    for sy in (-1, 1):
        hop[e0 * 8 + H.index((sx, sy, 1))] -= 0.25
        hop[(e0 + 1) * 8 + H.index((sx, sy, -1))] += 0.25
print(
    f"free pair on {n}^3 with sponge: charge q hops along z through 4 symmetric paths; field and pair exchange "
    f"energy only through q v hop (no spring, no damping imposed)",
    flush=True,
)
for m in [float(a) for a in sys.argv[1:]] or (1.0, 4.0, 16.0):
    E = np.zeros(C.shape[1])
    B = np.zeros(C.shape[0])
    q, x, v = 1.0, 0.0, 0.1
    k0 = 0.5 * m * v * v
    xs, ts = [], []
    for s in range(int(200 / dt)):
        B -= dt * (C @ E)
        E += dt * (CT @ B) - dt * q * v * hop
        v += dt * q * (hop @ E) / m
        x += dt * v
        E *= db
        B *= dpl
        xs.append(x)
        ts.append((s + 1) * dt)
    xs = np.array(xs)
    ts = np.array(ts)
    zc = ts[1:][np.diff(np.sign(xs - xs.mean())) != 0]
    per = 2 * np.mean(np.diff(zc[:8])) if len(zc) > 8 else np.nan
    env = [
        np.abs(xs[(ts > a) & (ts < a + 20)] - xs.mean()).max()
        for a in (10, 50, 100, 170)
    ]
    kin = 0.5 * m * v * v
    print(
        f"  mass {m:5.1f}: ringing period {per:6.2f} (omega {2 * np.pi / per:.3f}, lambda {1.2247 * per:5.1f} cells), "
        f"x envelope at t 10/50/100/170: "
        + " ".join(f"{e:.4f}" for e in env)
        + f", static offset {xs[-200:].mean():+.4f}",
        flush=True,
    )
