import sys

import numpy as np


def wrap(d, L):
    return d - L * np.round(d / L)


print(
    "run | speed | contraction centre offset (+ = ahead) | spread along / across (ratio) | contracted ahead / side / behind (r .5-2.5)"
)
for p in sys.argv[1:]:
    z = np.load(p)
    X, T, es, L = z["X"], z["T"], z["es"], float(z["L"])
    ctr = np.array([float(z["xc"]), float(z["c"]), float(z["c"])])
    base = X[T[:, 0]]
    cen = base + sum(wrap(X[T[:, j]] - base, L) for j in range(4)) / 4
    d = wrap(cen - ctr, L)
    r = np.linalg.norm(d, axis=1)
    w = np.where((r < 4) & (es < 0), -es, 0.0)
    off = (w * d[:, 0]).sum() / w.sum()
    sa = np.sqrt((w * (d[:, 0] - off) ** 2).sum() / w.sum())
    sc = np.sqrt((w * (d[:, 1] ** 2 + d[:, 2] ** 2) / 2).sum() / w.sum())
    cth = d[:, 0] / np.maximum(r, 1e-9)
    sh = (r >= 0.5) & (r < 2.5)
    cone = [
        es[sh & (cth > 0.7)].mean(),
        es[sh & (np.abs(cth) < 0.3)].mean(),
        es[sh & (cth < -0.7)].mean(),
    ]
    print(
        f"{p.split('/')[-1]} | {float(z['vel']):.1f} | {off:+.3f} | {sa:.3f} / {sc:.3f} ({sa / sc:.3f}) | {cone[0]:+.3e} / {cone[1]:+.3e} / {cone[2]:+.3e}"
    )
