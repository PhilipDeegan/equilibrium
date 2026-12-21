import sys

import numpy as np


def wrap(d, L):
    return d - L * np.round(d / L)


def crossings(v, x):
    i = np.where(np.sign(v[1:]) != np.sign(v[:-1]))[0]
    return x[i] + (x[i + 1] - x[i]) * v[i] / (v[i] - v[i + 1])


z = np.load(sys.argv[1])
rc = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
Y, X, L = z["Y"], z["X"], float(z["L"])
xc, c = float(z["xc"]), float(z["c"])
dist = 30.0
d = wrap(X - np.array([xc, c, c]), L)
u = wrap(Y - X, L)
rp = np.hypot(d[:, 1], d[:, 2])
ur = (u[:, 1] * d[:, 1] + u[:, 2] * d[:, 2]) / np.maximum(rp, 1e-9)
beh = -d[:, 0]
bins = np.arange(1.0, min(dist, L / 2) - 1.0, 1.0)
edge, core, outer = [], [], []
for lo in bins:
    m = (beh >= lo) & (beh < lo + 1)
    edge.append(ur[m & (np.abs(rp - rc) < 0.5)].mean())
    core.append(ur[m & (rp > 0.9) & (rp < 2.6)].mean())
    outer.append(ur[m & (rp > rc + 1) & (rp < rc + 2)].mean())
edge, core, outer = map(np.array, (edge, core, outer))
xb = bins + 0.5
de, dc, do = edge - edge.mean(), core - core.mean(), outer - outer.mean()
print(
    f"column edge (r_perp {rc}+-0.5), core ring (0.9-2.6), outside ({rc + 1}-{rc + 2}): radial displacement behind the mover, 1-spacing bins"
)
for i in range(0, len(xb), 2):
    print(
        f"  {xb[i]:5.1f} behind: edge {edge[i]:+.3e}  core {core[i]:+.3e}  outside {outer[i]:+.3e}"
    )
print(
    "  edge bulge/neck pattern (+ = bulging out, about its mean): "
    + "".join("+" if v > 0 else "-" for v in de)
)
print(
    "  core pattern:                                         "
    + "".join("+" if v > 0 else "-" for v in dc)
)
for name, v in [("edge", de), ("core", dc), ("outside", do)]:
    cr = crossings(v, xb)
    sp = 2 * np.diff(cr).mean() if len(cr) > 1 else np.nan
    print(
        f"  {name}: zero crossings at {', '.join(f'{x:.1f}' for x in cr)}; full-cycle spacing {sp:.2f}"
    )
cc = np.corrcoef(de, dc)[0, 1]
lags = range(-6, 7)
best = max(lags, key=lambda k: np.corrcoef(np.roll(de, k)[6:-6], dc[6:-6])[0, 1])
print(
    f"  edge vs core correlation {cc:+.2f}; best lag {best} spacings (corr {np.corrcoef(np.roll(de, best)[6:-6], dc[6:-6])[0, 1]:+.2f})"
)
