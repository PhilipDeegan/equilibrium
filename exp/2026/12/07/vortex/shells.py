from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent.parent / "fig"
d = np.load("/home/p/git/phare/master/ic_b.npz")
x, y, z = d["x"], d["y"], d["z"]
B2 = d["bx"] ** 2 + d["by"] ** 2 + d["bz"] ** 2
Bm = np.sqrt(B2)
X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
R = np.sqrt(X**2 + Y**2 + Z**2)
edges = np.arange(0, 5.06, 0.05)
idx = np.digitize(R.ravel(), edges)
prof = np.array(
    [
        Bm.ravel()[idx == k].mean() if np.any(idx == k) else np.nan
        for k in range(1, len(edges))
    ]
)
rc = 0.5 * (edges[1:] + edges[:-1])
lp = np.log10(prof)
trend = np.polyval(
    np.polyfit(rc[(rc > 0.5) & (rc < 4.8)], lp[(rc > 0.5) & (rc < 4.8)], 3), rc
)
res = lp - trend
peaks = [
    rc[k]
    for k in range(2, len(rc) - 2)
    if res[k] > res[k - 1]
    and res[k] > res[k + 1]
    and res[k] > res[k - 2]
    and res[k] > res[k + 2]
    and rc[k] > 0.5
]
print(
    "spherically averaged |B| (log10) residual from a smooth fit: local maxima (shells) at r = "
    + ", ".join(f"{p:.2f}" for p in peaks)
)
if len(peaks) > 1:
    print(
        "  spacings: "
        + ", ".join(f"{b - a:.2f}" for a, b in zip(peaks[:-1], peaks[1:]))
        + f"; ratios: "
        + ", ".join(f"{b / a:.2f}" for a, b in zip(peaks[:-1], peaks[1:]))
    )
fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
cy = len(y) // 2
im = ax[0].pcolormesh(
    x,
    z,
    np.log10(Bm[:, cy, :].T + 1e-12),
    cmap="Blues",
    shading="auto",
    vmin=-7,
    vmax=0,
)
ax[0].set(aspect="equal", xlabel="x", ylabel="z", title="log10 |B|, x-z plane")
fig.colorbar(im, ax=ax[0], shrink=0.85)
ax[1].plot(rc, res, color="#257de0", lw=2)
for p in peaks:
    ax[1].axvline(p, color="#9c9c9c", ls="--", lw=1)
ax[1].set(
    xlabel="r",
    ylabel="log10 <|B|>(r) minus smooth fit",
    title="Spherical shells: residual of the radial profile",
)
fig.tight_layout()
fig.savefig(OUT / "phare_shells.png", dpi=130)
print(f"saved {OUT / 'phare_shells.png'}")
