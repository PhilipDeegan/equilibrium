import copy
import sys

import numpy as np

from creutz3 import build

n, E, settle = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
g = build("random", n, int(E * 2 * n**3), 11, 0.5, 8)
for _ in range(settle):
    g.step()
if g.t % 2:
    g.step()
al = g.alike(0)
cost = 2 * al - 8
print(
    f"forced switch in build-and-release, n {n}, E {E}, settled {settle}; cost paid from the cell's own store (conserving); twin without it"
)
for name, want in (
    ("interior (8 of 8 alike)", 8),
    ("fringe 6 of 8", 6),
    ("fringe 5 of 8", 5),
    ("balanced 4 of 8", 4),
    ("unstable 2 of 8", 2),
):
    cand = np.argwhere((al == want) & (g.d[0] >= cost))
    if not len(cand):
        print(f"  {name}: no site whose store covers the cost {2 * want - 8}")
        continue
    i = tuple(cand[len(cand) // 2])
    h = copy.deepcopy(g)
    a = copy.deepcopy(g)
    h.d[0][i] -= cost[i]
    h.s[0][i] = 1 - h.s[0][i]
    assert h.total() == a.total()
    out = []
    back = None
    for s in range(1, 201):
        a.step()
        h.step()
        if back is None and a.s[0][i] == h.s[0][i] and s > 1:
            back = s
        if s in (2, 4, 8, 16, 32, 64, 200):
            nd = sum(
                int((a.s[k] != h.s[k]).sum() + (a.d[k] != h.d[k]).sum()) for k in (0, 1)
            )
            out.append(f"t{s} {nd}")
    print(
        f"  {name}: cost {int(cost[i])}, store {int(g.d[0][i])}; site first back in step with the twin at t {back}; differing sites "
        + ", ".join(out)
    )
