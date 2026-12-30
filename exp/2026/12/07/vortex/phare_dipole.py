from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent.parent / "fig"
d = np.load("/home/p/git/phare/master/ic_b.npz")
x, y, z = d["x"], d["y"], d["z"]
B = np.stack([d["bx"], d["by"], d["bz"]])
h = x[1] - x[0]
X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
R = np.sqrt(X**2 + Y**2 + Z**2)
Rc = np.hypot(X, Y)
B2 = (B**2).sum(0)
g = [np.gradient(B[k], h, h, h) for k in range(3)]
J = np.stack([g[2][1] - g[1][2], g[0][2] - g[2][0], g[1][0] - g[0][1]])
divB = g[0][0] + g[1][1] + g[2][2]
J2 = (J**2).sum(0)
JxB = np.stack(
    [J[1] * B[2] - J[2] * B[1], J[2] * B[0] - J[0] * B[2], J[0] * B[1] - J[1] * B[0]]
)
sinang = np.sqrt((JxB**2).sum(0) / np.maximum(J2 * B2, 1e-30))
lam = (J * B).sum(0) / np.maximum(B2, 1e-30)
cphi, sphi = -Y / np.maximum(Rc, 1e-9), X / np.maximum(Rc, 1e-9)
Bphi = B[0] * cphi + B[1] * sphi
BR = (B[0] * X + B[1] * Y) / np.maximum(Rc, 1e-9)
core = B2 > 0.01 * B2.max()
w = J2 * core
print(
    f"PHARE relaxed spheromak ic_b.npz: grid {B.shape[1:]}, spacing {h:.4f}, box +-{x[-1]:.2f}"
)
print(
    f"  energy: toroidal (B_phi^2) {np.sum(Bphi**2) / B2.sum():.3f}, poloidal {1 - np.sum(Bphi**2) / B2.sum():.3f}"
)
print(f"  |div B| / |curl B| (rms) {np.sqrt((divB**2).mean() / J2.mean()):.2e}")
print(
    f"  force-free: |J x B| / (|J||B|), J^2-weighted over |B|^2 > 1 % peak: mean {np.sum(sinang * w) / w.sum():.3f}; "
    f"fraction of current with angle < 10 deg: {np.sum(w * (sinang < np.sin(np.radians(10)))) / w.sum():.3f}"
)
lw = lam[core]
ww = w[core]
mu = np.sum(lw * ww) / ww.sum()
sd = np.sqrt(np.sum((lw - mu) ** 2 * ww) / ww.sum())
print(
    f"  lambda = J.B/B^2 in the core: weighted mean {mu:.3f}, spread {sd:.3f} ({sd / abs(mu):.2f} of mean)"
)
for name, sel in (
    ("axis (|x|,|y|<h)", (np.abs(X) < h) & (np.abs(Y) < h)),
    ("equator (|z|<h)", np.abs(Z) < h),
):
    rs, bs = [], []
    for lo, hi in (
        (1, 1.5),
        (1.5, 2),
        (2, 2.5),
        (2.5, 3),
        (3, 3.5),
        (3.5, 4),
        (4, 4.5),
    ):
        m = sel & (R >= lo) & (R < hi)
        rs.append(np.sqrt(lo * hi))
        bs.append(np.sqrt(B2[m].mean()))
    sl = np.diff(np.log(bs)) / np.diff(np.log(rs))
    print(
        f"  |B| along {name}: "
        + " ".join(f"r{r:.1f}:{b:.2e}" for r, b in zip(rs, bs))
        + " | local slopes "
        + " ".join(f"{s:.1f}" for s in sl)
        + " (dipole -3)"
    )
fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
cy = len(y) // 2
sl = (slice(None), cy, slice(None))
im = ax[0].pcolormesh(x, z, np.sqrt(B2[sl]).T, cmap="Blues", shading="auto")
ax[0].streamplot(
    x,
    z,
    B[0][sl].T,
    B[2][sl].T,
    color="#9c9c9c",
    density=1.4,
    linewidth=0.7,
    arrowsize=0.6,
)
ax[0].set(
    aspect="equal",
    xlabel="x",
    ylabel="z",
    title="|B| and poloidal field lines (x-z plane)",
)
fig.colorbar(im, ax=ax[0], shrink=0.8)
im = ax[1].pcolormesh(
    x,
    z,
    Bphi[sl].T,
    cmap="RdBu_r",
    shading="auto",
    vmin=-np.abs(Bphi).max(),
    vmax=np.abs(Bphi).max(),
)
ax[1].set(aspect="equal", xlabel="x", ylabel="z", title="toroidal B_phi (x-z plane)")
fig.colorbar(im, ax=ax[1], shrink=0.8)
lm = np.where(core[sl], lam[sl], np.nan)
im = ax[2].pcolormesh(
    x, z, lm.T, cmap="RdBu_r", shading="auto", vmin=mu - 3 * sd, vmax=mu + 3 * sd
)
ax[2].set(
    aspect="equal",
    xlabel="x",
    ylabel="z",
    title="lambda = J.B / B^2 where |B|^2 > 1 % peak",
)
fig.colorbar(im, ax=ax[2], shrink=0.8)
fig.tight_layout()
fig.savefig(OUT / "phare_dipole.png", dpi=130)
print(f"  saved {OUT / 'phare_dipole.png'}")
