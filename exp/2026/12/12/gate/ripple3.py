import copy
import sys

import numpy as np

from creutz3 import build

n, E, w = 81, float(sys.argv[1]), int(sys.argv[2])
seeds = [int(x) for x in sys.argv[3].split(",")]
c = n // 2
P = [np.indices((n,) * 3).transpose(1, 2, 3, 0).astype(float) + h for h in (0.0, 0.5)]
rr = [np.linalg.norm(((p - c) + n / 2) % n - n / 2, axis=-1) for p in P]
edges = np.arange(0, 40, 3.0)
mid = edges[:-1] + 1.5
vol = np.array(
    [
        sum(((rr[k] >= a) & (rr[k] < b)).sum() for k in (0, 1))
        for a, b in zip(edges[:-1], edges[1:])
    ]
)
times = (4, 8, 16, 32, 64, 128, 256)
acc = {t: np.zeros(len(mid)) for t in times}


def dens(m):
    return [m.d[k] + (8 - m.alike(k)) / 2 for k in (0, 1)]


for seed in seeds:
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
            acc[s] += np.array(
                [
                    sum(d[k][(rr[k] >= a) & (rr[k] < b)].sum() for k in (0, 1))
                    for a, b in zip(edges[:-1], edges[1:])
                ]
            )
print(
    f"build-and-release E {E}, n {n}, bump +2 in the stores within r {w / 2}, seeds {seeds}; excess per site in 3-cell shells from r 0 (x100)"
)
print("  shell mid r: " + " ".join(f"{x:5.1f}" for x in mid))
for t in times:
    prof = acc[t] / len(seeds) / vol
    tot = acc[t] / len(seeds)
    r2 = (tot * mid**2).sum() / tot.sum()
    print(
        f"  t {t:3d}:      "
        + " ".join(f"{100 * x:+5.1f}" for x in prof)
        + f"  | peak r {mid[np.argmax(prof)]:.1f}, <r^2> {r2:.0f}, total {tot.sum():.0f}"
    )
