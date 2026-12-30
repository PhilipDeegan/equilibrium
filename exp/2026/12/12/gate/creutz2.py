import argparse
import time

import numpy as np

from creutz import Creutz, fill_stores
from gate import SQ
from q2r import corr_length, roll

HEX_E = [(a, b, c) for a in (0, -1) for b in (0, -1) for c in (0, -1)]
HEX_O = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
DIRS = [
    [(1, o) for o in HEX_E] + [(0, o) for o in SQ],
    [(0, o) for o in HEX_O] + [(1, o) for o in SQ],
]


class Flow(Creutz):
    def __init__(self, s, d, cap, drop=2):
        super().__init__(s, d, cap)
        self.drop = drop

    def transfer(self):
        j = (self.t // 2) % 14
        d = self.d
        new = [x.copy() for x in d]
        moved = 0
        for k in (0, 1):
            t, o = DIRS[k][j]
            if j < 8 and k == 1:
                continue
            nb = roll(d[t], o)
            down = (d[k] - nb >= self.drop).astype(np.int64)
            up = (nb - d[k] >= self.drop).astype(np.int64)
            f = down - up
            new[k] -= f
            new[t] += np.roll(f, shift=o, axis=(0, 1, 2))
            moved += int(np.abs(f).sum())
        self.d = new
        return moved

    def step(self):
        mv = self.transfer()
        return super().step(), mv


def make(kind, n, target, cap, seed, q):
    rng = np.random.default_rng(seed)
    s = [
        (np.random.default_rng(seed).random((n, n, n)) < q).astype(int) for _ in (0, 1)
    ]
    if kind == "random":
        return Flow(s, [np.zeros((n, n, n)), np.zeros((n, n, n))], cap)
    s = [np.ones((n, n, n)), np.ones((n, n, n))]
    if kind == "slab":
        s[0][: n // 2] = 0
        s[1][: n // 2] = 0
    g = Flow(s, [np.zeros((n, n, n)), np.zeros((n, n, n))], cap)
    rest = target - g.bonds()
    rest -= rest % 2
    g.d = fill_stores(n, rest, 10**9, rng)
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--q", type=float, default=0.25)
    ap.add_argument("--cap", type=int, default=8)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--kinds", default="random,ordered,slab")
    a = ap.parse_args()
    s = [
        (np.random.default_rng(11).random((a.n,) * 3) < a.q).astype(int) for _ in (0, 1)
    ]
    target = Creutz(s, [np.zeros_like(s[0])] * 2, a.cap).bonds()
    N = 2 * a.n**3
    print(
        f"moving stores (each tick one face direction (cycling the 14): 1 crosses it if >= 2 lower; switch if the store covers the cost, cap {a.cap}) "
        f"n {a.n}: total {target / N:.3f} per site",
        flush=True,
    )
    for kind in a.kinds.split(","):
        g = make(kind, a.n, target, a.cap, 11, a.q)
        T0 = g.total()
        t0 = time.time()
        rows = []
        for t in range(1, a.steps + 1):
            fl, mv = g.step()
            rows.append((fl, mv))
            if t % (a.steps // 4) == 0:
                w = np.array(rows[-(a.steps // 4) :])
                xi = np.mean([corr_length(x)[0] for x in g.s])
                m = np.mean([2 * x.mean() - 1 for x in g.s])
                print(
                    f"  {kind:7s} t {t}: walls {g.bonds() / N:.3f}, stores {(g.d[0].mean() + g.d[1].mean()) / 2:.3f} (max {max(x.max() for x in g.d)}), "
                    f"|m| {abs(m):.3f}, switches/site/tick {w[:, 0].mean() / a.n**3:.4f}, store moves/site/tick {w[:, 1].mean() / N:.4f}, "
                    f"island length {xi:.1f}, conserved {g.total() == T0} | {time.time() - t0:.0f}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
