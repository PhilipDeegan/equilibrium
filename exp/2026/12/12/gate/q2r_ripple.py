import copy
import sys

import numpy as np

from q2r import Q2R, make

n, q, settle = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
rng = np.random.default_rng(7)
g = Q2R(*make("slab", n, q, rng))
for _ in range(settle):
    g.step()
if g.t % 2:
    g.step()
up = g.up_nb(0)
s0 = g.s[0]
x = np.arange(n)[:, None, None] * np.ones((1, n, n), int)
inside = (np.abs(x - 3 * n // 4) <= 2) & (s0 == 1) & (up == 8)
cand = {"interior (all 8 neighbours alike)": np.argwhere(inside)}
for b in (3, 5, 2, 6):
    m = (s0 == 1) & (up == b) & ~inside
    if m.any():
        cand[f"fringe ({b} of 8 neighbours alike)"] = np.argwhere(m)
print(
    f"Q2R ripple: slab start q {q}, n {n}, settled {settle} ticks; forced flip of one ev site in a copy, twin without it"
)
for name, sites in cand.items():
    i = tuple(sites[len(sites) // 2])
    h = copy.deepcopy(g)
    h.s[0][i] = 1 - h.s[0][i]
    dE = h.energy() - g.energy()
    a, b = copy.deepcopy(g), h
    out = []
    for s in range(1, 401):
        a.step()
        b.step()
        if s in (2, 10, 50, 100, 200, 400):
            d = [a.s[k] != b.s[k] for k in (0, 1)]
            nd = sum(int(z.sum()) for z in d)
            pos = [np.argwhere(z) + (0.5 if k else 0.0) for k, z in enumerate(d)]
            p = np.concatenate(pos) if nd else np.zeros((0, 3))
            r = (
                np.linalg.norm(((p - np.array(i)) + n / 2) % n - n / 2, axis=1)
                if nd
                else np.array([0.0])
            )
            out.append(
                f"t {s}: differ {nd} (max r {r.max():.1f}), forced site {'restored' if a.s[0][i] == b.s[0][i] else 'still flipped'}"
            )
    print(f"  {name}: energy cost {dE} bonds; " + "; ".join(out))
