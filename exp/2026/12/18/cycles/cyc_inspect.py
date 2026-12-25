import argparse
import time

import numpy as np
from cycles import SCHED, key, ref, setup, spread
from swap import census


def cycle(g, n, tmax):
    seen = {}
    for t in range(tmax + 1):
        if t % SCHED == 0:
            r = ref(g)
            kk = key(g, r)
            if kk in seen:
                t1, r1 = seen[kk]
                return (
                    t1,
                    t - t1,
                    tuple(int(v) for v in (((r - r1) + n // 2) % n - n // 2)),
                )
            seen[kk] = (t, r)
        g.step()
    return None


def describe(g, n, bg):
    r = ref(g)
    M, f1, f2, f3, f4 = census(g)
    ex = []
    for lat in (0, 1):
        w = np.argwhere(g.d[lat] != bg)
        ex.append(((w + 0.5 * lat - r) + n / 2) % n - n / 2)
    ex = np.concatenate(ex)
    far = float(np.linalg.norm(ex, axis=1).max()) if len(ex) else 0.0
    excess = float(sum((g.d[lat] - bg).sum() for lat in (0, 1)))
    return f"minority {M}: single {f1} small {f2} 8+ {f3} main {f4} | spread {spread(g, n, r):.2f} | store excess {excess:.0f} on {len(ex)} sites, farthest {far:.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--k", type=int, default=24)
    ap.add_argument("--bg", type=int, default=0)
    ap.add_argument("--e", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tmax", type=int, default=64000)
    ap.add_argument("--kicks", type=int, default=6)
    ap.add_argument("--kamp", type=int, default=1)
    a = ap.parse_args()
    t0 = time.time()
    g = setup(a.n, a.k, a.bg, a.e, a.seed)
    T0 = g.total()
    c = cycle(g, a.n, a.tmax)
    print(
        f"inspect n {a.n} k {a.k} bg {a.bg} e {a.e} seed {a.seed}: cycle {c} | {describe(g, a.n, a.bg)} | E kept {g.total() == T0} | {time.time() - t0:.0f}s",
        flush=True,
    )
    if c is None or c[2] != (0, 0, 0):
        return
    rng = np.random.default_rng(7)
    for i in range(a.kicks):
        lat = int(rng.integers(2))
        w = np.argwhere(g.s[lat] == 1)
        x = tuple(w[rng.integers(len(w))])
        g.d[lat][x] += a.kamp
        c = cycle(g, a.n, a.tmax)
        print(
            f"  kick {i + 1} (+{a.kamp} store at a cluster site): cycle {c} | {describe(g, a.n, a.bg)} | {time.time() - t0:.0f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
