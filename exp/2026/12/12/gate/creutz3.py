import argparse
import time

import numpy as np

from creutz import Creutz, fill_stores
from q2r import roll


def corr_length(s):
    x = 2 * s.astype(float) - 1
    x = x - x.mean()
    v = (x * x).mean()
    if v == 0:
        return 0.0, []
    for l in range(1, s.shape[0] // 2):
        c = np.mean([(x * np.roll(x, l, axis=ax)).mean() for ax in (0, 1, 2)]) / v
        if c < np.exp(-1):
            return float(l), []
    return float(s.shape[0] // 2), []


HEX_E = [(a, b, c) for a in (0, -1) for b in (0, -1) for c in (0, -1)]
HEX_O = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]


class Release(Creutz):
    def __init__(self, s, d, R=8):
        super().__init__(s, d, 10**9)
        self.R = R

    def topple(self, k):
        other = 1 - k
        offs = HEX_O if other == 1 else HEX_E
        top = (self.d[k] >= self.R).astype(np.int64)
        self.d[k] = self.d[k] - 8 * top
        self.d[other] = self.d[other] + sum(roll(top, o) for o in offs)
        return int(top.sum())

    def step(self):
        k = self.t % 2
        tp = self.topple(k)
        return super().step(), tp


def build(kind, n, target, seed, q, R):
    s = [
        (np.random.default_rng(seed).random((n, n, n)) < q).astype(int) for _ in (0, 1)
    ]
    z = [np.zeros((n, n, n)), np.zeros((n, n, n))]
    if kind == "random":
        g = Release(s, z, R)
    else:
        s = [np.ones((n, n, n)), np.ones((n, n, n))]
        if kind == "slab":
            s[0][: n // 2] = 0
            s[1][: n // 2] = 0
        g = Release(s, z, R)
    rest = target - g.bonds()
    if rest < 0:
        return None
    rest -= rest % 2
    if rest:
        g.d = fill_stores(n, rest, 10**9, np.random.default_rng(seed))
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--E", type=float, default=3.0)
    ap.add_argument("--R", type=int, default=8)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--kinds", default="random,ordered,slab")
    a = ap.parse_args()
    N = 2 * a.n**3
    target = int(a.E * N)
    print(
        f"build-and-release: a store at >= {a.R} gives 1 to each of its 8 hex neighbours; a cell switches if its store covers the cost; "
        f"n {a.n}, total {a.E} per site",
        flush=True,
    )
    for kind in a.kinds.split(","):
        g = build(kind, a.n, target, 11, 0.5, a.R)
        if g is None:
            print(f"  {kind}: energy too low for this start")
            continue
        T0 = g.total()
        t0 = time.time()
        rows = []
        for t in range(1, a.steps + 1):
            rows.append(g.step())
            if t % (a.steps // 4) == 0:
                w = np.array(rows[-(a.steps // 4) :])
                xi = np.mean([corr_length(x)[0] for x in g.s])
                m = np.mean([2 * x.mean() - 1 for x in g.s])
                print(
                    f"  {kind:7s} t {t}: walls {g.bonds() / N:.3f}, stores {(g.d[0].mean() + g.d[1].mean()) / 2:.3f} (max {max(x.max() for x in g.d)}), "
                    f"|m| {abs(m):.3f}, switches/site/tick {w[:, 0].mean() / a.n**3:.4f}, releases/site/tick {w[:, 1].mean() / a.n**3:.4f}, "
                    f"island length {xi:.1f}, conserved {g.total() == T0} | {time.time() - t0:.0f}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
