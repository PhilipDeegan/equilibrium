import copy
import sys

import numpy as np

from scale import density, make
from creutz3 import build

FAM = {
    "[100]": [np.eye(3)[a] * s for a in range(3) for s in (1, -1)],
    "[110]": [
        np.array(v, float) / np.sqrt(2)
        for v in [(a, b, 0) for a in (1, -1) for b in (1, -1)]
        + [(a, 0, b) for a in (1, -1) for b in (1, -1)]
        + [(0, a, b) for a in (1, -1) for b in (1, -1)]
    ],
    "[111]": [
        np.array((a, b, c), float) / np.sqrt(3)
        for a in (1, -1)
        for b in (1, -1)
        for c in (1, -1)
    ],
}

mode = sys.argv[1]
if mode == "geo":
    for n in (32, 64, 128, 256):
        c = n // 2
        g = np.indices((n,) * 3).reshape(3, -1).T.astype(float) - c
        r = np.concatenate([np.linalg.norm(g, axis=1), np.linalg.norm(g + 0.5, axis=1)])
        row = []
        for R in (2, 4, 8, 16, 32, 64, 120):
            if R < n / 2:
                N = int((r <= R).sum())
                row.append(f"r {R}: {3 * N / (2 * R**3):.4f}")
        print(
            f"BCC ball count, box {n}: sites within r / (density 2 x r^3/3) -> "
            + ", ".join(row)
        )
    sys.exit()

n, w, seeds = 81, int(sys.argv[2]), [int(x) for x in sys.argv[3].split(",")]
E = float(sys.argv[4]) if len(sys.argv) > 4 else None


def dens(m):
    if E is None:
        return density(m)
    return [m.d[k] + (8 - m.alike(k)) / 2 for k in (0, 1)]


c = n // 2
P = [np.indices((n,) * 3).transpose(1, 2, 3, 0).astype(float) + h for h in (0.0, 0.5)]
X = [((p - c) + n / 2) % n - n / 2 for p in P]
rr = [np.linalg.norm(x, axis=-1) for x in X]
U = [x / np.maximum(r, 1e-9)[..., None] for x, r in zip(X, rr)]
cone = {
    nm: [np.max(np.stack([u @ v for v in vs]), 0) > 0.9 for u in U]
    for nm, vs in FAM.items()
}
edges = np.arange(w / 2, 40, 3.0)
times = (8, 16, 24, 32, 40, 48) if E is None else (8, 16, 32, 64, 128, 192)
acc = {t: np.zeros((len(edges) - 1, 4)) for t in times}
geo = np.zeros((len(edges) - 1, 4))
for seed in seeds:
    if E is None:
        g = make(n, 4, 600, seed)
        h = copy.deepcopy(g)
        for k in (0, 1):
            h.r[k][rr[k] <= w / 2] += 2
    else:
        g = build("random", n, int(E * 2 * n**3), seed, 0.5, 8)
        for _ in range(2000):
            g.step()
        if g.t % 2:
            g.step()
        h = copy.deepcopy(g)
        for k in (0, 1):
            h.d[k][rr[k] <= w / 2] += 2
    for s in range(1, max(times) + 1):
        g.step()
        h.step()
        if s in times:
            d = [dens(h)[k] - dens(g)[k] for k in (0, 1)]
            for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
                sh = [(rr[k] >= a) & (rr[k] < b) for k in (0, 1)]
                acc[s][i, 0] += sum(d[k][sh[k]].sum() for k in (0, 1))
                for j, nm in enumerate(FAM, 1):
                    acc[s][i, j] += sum(
                        d[k][sh[k] & cone[nm][k]].sum() for k in (0, 1)
                    ) / sum((sh[k] & cone[nm][k]).sum() for k in (0, 1))
for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
    sh = [(rr[k] >= a) & (rr[k] < b) for k in (0, 1)]
    geo[i, 0] = sum(int(sh[k].sum()) for k in (0, 1))
V = 2 * (edges[1:] ** 3 - edges[:-1] ** 3) / 3
print(
    f"4pi test: {'lattice gas fill 4' if E is None else f'build-and-release E {E}'}, n {n}, bump +2 within r {w / 2}, seeds {seeds}; shells of 3 from the bump edge."
)
print(
    "  Omega = shell total / (per-site excess along a direction family x density x shell r^3 volume/3); 4pi = 12.566 if isotropic."
)
print(
    "  lattice alone (every site = 1): " + " ".join(f"{x:.2f}" for x in geo[:, 0] / V)
)
for t in times:
    T, e = acc[t][:, 0], acc[t][:, 1:]
    good = T > 0.15 * T.max()
    parts = []
    for j, nm in enumerate(FAM):
        om = T[good] / (e[good, j] * V[good])
        wt = T[good] / T[good].sum()
        parts.append(f"{nm} {np.sum(om * wt):6.2f}")
    print(
        f"  t {t:2d}: shells used r {edges[:-1][good].min() if good.any() else 0:.1f}-{edges[1:][good].max() if good.any() else 0:.1f}, "
        f"excess-weighted Omega: " + ", ".join(parts)
    )
