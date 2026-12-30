import copy
import sys

import numpy as np

from scale import density, make

n, w, amp = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
c = n // 2
P = [np.indices((n,) * 3).transpose(1, 2, 3, 0).astype(float) + h for h in (0.0, 0.5)]
rr = [np.linalg.norm(((p - c) + n / 2) % n - n / 2, axis=-1) for p in P]
edges = np.arange(0, 41, 3)
prof = {}
for seed in (5, 6, 7):
    g = make(n, 4, 600, seed)
    h = copy.deepcopy(g)
    for k in (0, 1):
        h.r[k][rr[k] <= w / 2] += amp
    for s in range(1, 49):
        g.step()
        h.step()
        if s in (0, 8, 16, 24, 32, 40, 48):
            d = [density(h)[k] - density(g)[k] for k in (0, 1)]
            sh = np.array(
                [
                    sum(d[k][(rr[k] >= a) & (rr[k] < a + 3)].sum() for k in (0, 1))
                    for a in edges
                ]
            )
            vol = np.array(
                [
                    sum(((rr[k] >= a) & (rr[k] < a + 3)).sum() for k in (0, 1))
                    for a in edges
                ]
            )
            prof.setdefault(s, []).append(sh / vol)
print(
    f"excess per site in 3-cell shells, bump +{amp} within radius {w / 2}, fill 4, n {n}, mean of 3 seeds; shells start at {list(edges)}"
)
for s, v in prof.items():
    m = np.mean(v, 0)
    print(
        f"  t {s:2d}: "
        + " ".join(f"{x:+.3f}" for x in m)
        + f"  | peak shell at r {edges[np.argmax(m)] + 1.5}"
    )
