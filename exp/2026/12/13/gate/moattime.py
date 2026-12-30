import argparse
import time

import numpy as np

from swap import Swap, fill_stores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=56)
    ap.add_argument("--E", type=float, default=2.0)
    ap.add_argument("--R", type=float, default=7.0)
    ap.add_argument("--steps", type=int, default=200000)
    ap.add_argument("--win", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    n, c = a.n, a.n / 2
    P = [
        np.indices((n,) * 3).transpose(1, 2, 3, 0).astype(float) + h for h in (0.0, 0.5)
    ]
    r = [np.linalg.norm(((p - c) + n / 2) % n - n / 2, axis=-1) for p in P]
    s = [(x <= a.R).astype(int) for x in r]
    g = Swap(s, [np.zeros((n,) * 3), np.zeros((n,) * 3)])
    g.pool = True
    rest = int(a.E * 2 * n**3) - g.bonds()
    rest -= rest % 2
    g.d = fill_stores(n, rest, 10**9, np.random.default_rng(a.seed))
    T0 = g.total()
    Em = T0 / (2 * n**3)
    D = np.concatenate([x.ravel() for x in r]) - a.R
    edges = np.arange(0, min(n / 2 * np.sqrt(3) - a.R, 40), 1.0)
    sel = [(D >= lo) & (D < lo + 1) for lo in edges]
    print(
        f"moat in time: swap --pool, n {n}, E {a.E} (mean total energy per site {Em:.4f}), ball radius {a.R}, seed {a.seed}; "
        f"window means of total energy per site minus the global mean, by distance from the ball surface",
        flush=True,
    )
    t0 = time.time()
    t = 0
    while t < a.steps:
        acc = np.zeros(2 * n**3)
        cnt = 0
        for k in range(a.win):
            g.step()
            if k % 4 == 0:
                acc += np.concatenate(
                    [(g.d[j] + (8 - g.alike(j)) / 2).ravel() for j in (0, 1)]
                )
                cnt += 1
        t += a.win
        e = acc / cnt - Em
        prof = np.array([e[x].mean() for x in sel])
        neg = np.where(prof < 0)[0]
        i0 = int(np.argmin(prof[:4]))
        z = next((d for d in range(i0, len(prof)) if prof[d] >= 0), -1)
        m = np.concatenate([x.ravel() for x in g.s]) == 1
        print(
            f"  t {t:6d}: zero at d {z:3d} | ball {int(m[D < 0].sum())} vapour {int(m[D >= 0].sum())} | far {prof[-3:].mean():+.3f} | "
            + " ".join(f"{x:+.2f}" for x in prof[:24])
            + f" | conserved {g.total() == T0} | {time.time() - t0:.0f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
