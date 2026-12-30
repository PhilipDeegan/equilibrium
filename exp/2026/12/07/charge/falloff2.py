import numpy as np

from big_antenna import HEX, build

n, sponge, T, dt = 64, 12, 6.0, 0.25
C, r = build(n)
CT = C.T.tocsr()
c = n // 2
pos = r.astype(float) / 2 - c
rb = np.repeat(pos, 8, axis=0) + np.tile(np.array(HEX, float) / 4, (n**3, 1))
R = np.linalg.norm(rb, axis=1)
cos = np.abs(rb[:, 2]) / np.maximum(R, 1e-9)
de = np.min(np.minimum(rb + c, c - rb), axis=1)
pp = np.tile(pos, (24, 1))
dp = np.min(np.minimum(pp + c, c - pp), axis=1)
e0 = (c * n + c) * n + c
hop = np.zeros(C.shape[1])
hop[e0 * 8 + 7] = -1
hop[(e0 + 1) * 8 + 6] = 1
w = 2 * np.pi / T
for smax in (0.0, 0.5):
    db = np.exp(-smax * np.clip((sponge - de) / sponge, 0, 1) ** 2 * dt)
    dpl = np.exp(-smax * np.clip((sponge - dp) / sponge, 0, 1) ** 2 * dt)
    E = np.zeros(C.shape[1])
    B = np.zeros(C.shape[0])
    res = {}
    for s in range(int(84 / dt)):
        t = s * dt
        E -= dt * w * np.cos(w * t) * hop
        B -= dt * (C @ E)
        E += dt * (CT @ B)
        E *= db
        B *= dpl
        for t_mark in (26.0, 84.0 - dt):
            if abs(t - (t_mark - T)) < dt / 2:
                res[t_mark] = [np.zeros_like(E), 0]
        for t_mark, acc in res.items():
            if t_mark - T <= t <= t_mark:
                acc[0] += E**2
                acc[1] += 1
    for t_mark, (acc, k) in sorted(res.items()):
        acc = acc / k
        prof = []
        for lo, hi in ((3, 5), (5, 8), (8, 12), (12, 16), (16, 20)):
            prof.append(acc[(R >= lo) & (R < hi) & (cos < 0.3)].mean())
        sl = np.polyfit(np.log([4, 6.5, 10, 14, 18]), np.log(prof), 1)[0]
        print(
            f"sponge {smax} t~{t_mark:.0f}: equatorial E^2 r 4..18 "
            + " ".join(f"{p:.2e}" for p in prof)
            + f"  slope {sl:.2f}",
            flush=True,
        )
