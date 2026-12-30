"""How far a coil reaches into the base: density departure (1 - rho) and phase-flow speed |grad theta| vs distance d to
the nearest core cell (rho < 0.25), from a saved walk state. Cells nearer the sponge (r > r_in - margin) are dropped.
Power-law slope fits over d in [2 xi, dmax]; vortex reference: straight line vortex 1 - rho ~ xi^2 / d^2, speed ~ 1/d;
closed ring far field speed ~ 1/d^3."""

import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from equilibrium.substrate.walk import rest_state, to_complex

name, m, root = sys.argv[1], float(sys.argv[2]), Path(sys.argv[3])
times = [int(a) for a in sys.argv[4:]]
XI, MARGIN, NSUB = 3.9, 6.0, 400000
d = root / name
pos = np.load(d / "pos.npy")
r = np.linalg.norm(pos, axis=1)
r_in = 0.75 * r.max()
v, _ = rest_state(m)
tree = cKDTree(pos)
rng = np.random.default_rng(1)
edges = np.array([0, 2, 4, 6, 8, 10, 13, 16, 20, 25, 30, 36, 43, 51, 60, 70, 80])
mid = np.sqrt(edges[1:] * edges[:-1].clip(1))
out = {}
for tt in times:
    s = np.load(d / f"state_t{tt:05d}.npz")
    rho = np.sum(s["L"] ** 2, 1) + np.sum(s["R"] ** 2, 1)
    amp = np.concatenate([to_complex(s["L"]), to_complex(s["R"])], 1) @ v.conj()
    core = (rho < 0.25) & (r < r_in)
    keep = np.flatnonzero(r < r_in - MARGIN)
    sub = rng.choice(keep, min(NSUB, len(keep)), replace=False)
    dist = cKDTree(pos[core]).query(pos[sub])[0]
    dsp = r_in - r[sub]
    ok = dist < dsp
    sub, dist = sub[ok], dist[ok]
    nd, nb = tree.query(pos[sub], k=15)
    nd, nb = nd[:, 1:], nb[:, 1:]
    good = nd < 1.01
    dph = np.angle(amp[nb] / amp[sub][:, None])
    vec = (pos[nb] - pos[sub][:, None]) / np.where(nd > 0, nd, 1)[..., None]
    # least-squares phase gradient from the 14 neighbours (8 at sqrt3/2, 6 at 1)
    A = vec * nd[..., None] * good[..., None]
    b = dph * good
    G = np.linalg.solve(
        np.einsum("nki,nkj->nij", A, A) + 1e-9 * np.eye(3),
        np.einsum("nki,nk->ni", A, b)[..., None],
    )[..., 0]
    speed = np.linalg.norm(G, axis=1)
    defi = 1 - rho[sub]
    bins = np.digitize(dist, edges) - 1
    rows = []
    for k in range(len(edges) - 1):
        sel = bins == k
        if sel.sum() < 50:
            rows.append((mid[k], sel.sum(), np.nan, np.nan, np.nan))
            continue
        rows.append(
            (
                mid[k],
                sel.sum(),
                np.mean(defi[sel]),
                np.median(speed[sel]),
                np.mean(np.abs(defi[sel])),
            )
        )
    rows = np.array(rows)
    out[tt] = rows
    fit = (rows[:, 0] >= 2 * XI) & np.isfinite(rows[:, 2])
    sd = np.polyfit(np.log(rows[fit, 0]), np.log(np.abs(rows[fit, 4]) + 1e-12), 1)[0]
    sv = np.polyfit(np.log(rows[fit, 0]), np.log(rows[fit, 3] + 1e-12), 1)[0]
    print(
        f"t {tt}: r_in {r_in:.1f}; fit d {rows[fit, 0].min():.0f}-{rows[fit, 0].max():.0f}: |1-rho| ~ d^{sd:+.2f}, "
        f"speed ~ d^{sv:+.2f}",
        flush=True,
    )
    for row in rows:
        print(
            f"   d {row[0]:5.1f} n {int(row[1]):6d}  1-rho {row[2]:+.2e}  |1-rho| {row[4]:.2e}  speed {row[3]:.2e}"
        )
np.savez(
    Path(__file__).resolve().parent / f"reach_{name.split('_q1')[0]}.npz",
    **{f"t{k}": v_ for k, v_ in out.items()},
    cols="d_mid n mean(1-rho) median(speed) mean|1-rho|",
)
