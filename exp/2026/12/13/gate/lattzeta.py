import time

import numpy as np
from scipy.special import jv

rho = 2.0
rng = np.random.default_rng(7)


def count(r, c):
    lo = np.floor(c - r - 1).astype(int)
    hi = np.ceil(c + r + 1).astype(int)
    ax = [np.arange(lo[i], hi[i] + 1) for i in range(3)]
    tot = 0
    for h in (0.0, 0.5):
        d2 = sum(
            ((ax[i] + h - c[i]) ** 2).reshape([-1 if j == i else 1 for j in range(3)])
            for i in range(3)
        )
        tot += int((d2 <= r * r).sum())
    return tot


def dual(K):
    m = int(np.ceil(K)) + 1
    g = np.arange(-m, m + 1)
    k = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    k = k[(k.sum(1) % 2 == 0)]
    n = np.linalg.norm(k, axis=1)
    return n[(n > 0) & (n <= K)]


K = 60.0
kn = dual(K)
tail4 = 2 * np.pi / K
Z4 = (kn**-4.0).sum() + tail4
print(
    f"BCC (density 2), dual FCC (k integer, even sum), {len(kn)} dual vectors |k| <= {K}; Epstein zeta Z*(4) = {Z4:.6f} (tail {tail4:.2e})"
)
print(
    "r | rms(N - V) measured over random centres (n) | predicted exact dual sum | asymptotic rho r sqrt(Z*(4)/2)/pi | relative rms error on pi"
)
for r, M in (
    (2, 2000),
    (4, 2000),
    (8, 2000),
    (16, 2000),
    (24, 2000),
    (32, 2000),
    (48, 2000),
    (64, 2000),
):
    t0 = time.time()
    V = rho * 4 / 3 * np.pi * r**3
    P = np.array([count(r, rng.random(3) * 1.0) - V for _ in range(M)])
    z = 2 * np.pi * r * kn
    pred = (
        rho**2 * ((r / kn) ** 3 * jv(1.5, z) ** 2).sum()
        + rho**2 * r**2 / (2 * np.pi**2) * tail4
    )
    asym = rho * r * np.sqrt(Z4 / 2) / np.pi
    rms, err = np.sqrt((P**2).mean()), np.sqrt((P**2).mean()) / np.sqrt(2 * M)
    print(
        f"  r {r:3d}: measured {rms:9.3f} +- {err:6.3f} (mean {P.mean():+7.3f}, {M} centres) | exact {np.sqrt(pred):9.3f} | asymptotic {asym:9.3f} | rel {rms / V:.2e} | {time.time() - t0:.0f}s",
        flush=True,
    )
