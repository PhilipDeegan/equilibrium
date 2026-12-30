import sys
import time

import numpy as np

from gate import Gate


def main():
    n, N, T = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    g = Gate(n, T)
    c = n // 2
    g.s[0][c, c, c] += N
    M0 = g.total()
    t0 = time.time()
    steps = 0
    while True:
        sent, _ = g.step()
        steps += 1
        if sent == 0 or steps > 200000:
            break
    print(
        f"pile n {n} N {N} T {T}: rest after {steps} steps (still moving: {sent > 0}), count conserved {g.total() == M0}, "
        f"peak {g.s[0][c, c, c] - 1} | {time.time() - t0:.0f}s"
    )
    P = g.pos()
    for name, u in [("[100]", (1, 0, 0)), ("[110]", (1, 1, 0)), ("[111]", (1, 1, 1))]:
        u = np.array(u) / np.linalg.norm(u)
        best = []
        for k in (0, 1):
            x = P[k] - c
            r = np.linalg.norm(x, axis=-1)
            al = np.abs((x @ u) / np.maximum(r, 1e-9) - 1) < 1e-6
            m = al & (g.s[k] > 1)
            best.append(r[m].max() if m.any() else 0)
        print(f"  extent along {name}: {max(best):.2f}")
    h = []
    for k in (0, 1):
        x = P[k] - c
        r = np.linalg.norm(x, axis=-1)
        h.append((r[g.s[k] > 1], g.s[k][g.s[k] > 1] - 1))
    r = np.concatenate([a for a, _ in h])
    v = np.concatenate([b for _, b in h])
    for lo in range(0, int(r.max()) + 1, max(1, int(r.max()) // 8)):
        m = (r >= lo) & (r < lo + 1)
        if m.any():
            print(
                f"  r {lo}-{lo + 1}: height mean {v[m].mean():.2f} min {v[m].min()} max {v[m].max()}"
            )


if __name__ == "__main__":
    main()
