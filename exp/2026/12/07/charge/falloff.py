import numpy as np

from big_antenna import HEX, build

n = 64
C, r = build(n)
CT = C.T.tocsr()
c = n // 2
pos = r.astype(float) / 2 - c
rb = np.repeat(pos, 8, axis=0) + np.tile(np.array(HEX, float) / 4, (n**3, 1))
R = np.linalg.norm(rb, axis=1)
cos = np.abs(rb[:, 2]) / np.maximum(R, 1e-9)
e0 = (c * n + c) * n + c
e1 = e0 + 1
hop = np.zeros(C.shape[1])
hop[e0 * 8 + 7] = -1
hop[e1 * 8 + 6] = 1
pp = np.repeat(pos, 24, axis=0) + 0.0
Rp = np.linalg.norm(pp, axis=1)
dt = 0.25
for T in (6.0, 12.0):
    w = 2 * np.pi / T
    E = np.zeros(C.shape[1])
    B = np.zeros(C.shape[0])
    tend = 26.0
    accE = np.zeros_like(E)
    accB = np.zeros_like(B)
    cnt = 0
    for s in range(int(tend / dt)):
        t = s * dt
        E -= dt * w * np.cos(w * t) * hop
        B -= dt * (C @ E)
        E += dt * (CT @ B)
        if t > tend - T:
            accE += E**2
            accB += B**2
            cnt += 1
    accE /= cnt
    accB /= cnt
    print(
        f"T {T:.0f}, t {tend:.0f} (front at r ~ {1.2247 * tend:.0f}): shell totals (all angles) of E^2 + B^2 times 1 "
        f"(flux conservation => shell energy per unit r constant in the far zone)",
        flush=True,
    )
    for lo, hi in ((3, 5), (5, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 28)):
        se = accE[(R >= lo) & (R < hi)].sum() / (hi - lo)
        sb = accB[(Rp >= lo) & (Rp < hi)].sum() / (hi - lo)
        eq = accE[(R >= lo) & (R < hi) & (cos < 0.3)].mean()
        print(
            f"   r {lo:2d}-{hi:2d}: shell energy per unit r  E {se:.3e}  B {sb:.3e}; equatorial E^2 per bond {eq:.2e}",
            flush=True,
        )
