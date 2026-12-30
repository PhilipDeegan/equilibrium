import sys

import numpy as np

from swap import Swap, start

st, E, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rng = np.random.default_rng(3)
w = Swap(n, "context")
start(w, st, E, rng)
for _ in range(1500):
    w.step()
seen = {}
for s in range(1500, 1800):
    key = w.s[0].tobytes() + w.s[1].tobytes()
    if key in seen:
        print(
            f"{st} E {E} n {n}: state at t {s} equals t {seen[key]}: period {s - seen[key]}"
        )
        break
    seen[key] = s
    w.step()
else:
    print(f"{st}: no repeat within 300 steps")
x = [w.s[k] - 1 for k in (0, 1)]
print(
    f"  excess per site: ev {x[0].mean():.3f}, od {x[1].mean():.3f}; isolated singles: all excess are 1s: {max(a.max() for a in x) == 1}"
)
pos = [np.argwhere(a > 0) for a in x]
nn_hex = 0
nn_sq = 0
for k in (0, 1):
    for t, o in w.dirs[k]:
        m = (x[k] > 0) & (
            np.roll(x[t], shift=(-o[0], -o[1], -o[2]), axis=(0, 1, 2)) > 0
        )
        if t != k:
            nn_hex += int(m.sum())
        else:
            nn_sq += int(m.sum())
print(
    f"  occupied-occupied neighbour links: hex {nn_hex // 2 if False else nn_hex}, square {nn_sq // 2}; random expectation hex {8 * x[0].mean() * (x[0] > 0).sum() * 2:.0f}"
)
