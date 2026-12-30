import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "12" / "12" / "gate"))

from creutz3 import Release, build, corr_length


class Barrier(Release):
    def __init__(self, s, d, B, R=8):
        super().__init__(s, d, R)
        self.B = B

    def switch(self, k):
        cost = 2 * self.alike(k) - 8
        nd = self.d[k] - cost
        flip = (nd >= 0) & (self.d[k] >= self.B)
        self.s[k] = np.where(flip, 1 - self.s[k], self.s[k])
        self.d[k] = np.where(flip, nd, self.d[k])
        self.t += 1
        return int(flip.sum())

    def step(self):
        k = self.t % 2
        tp = self.topple(k)
        return self.switch(k), tp


def make(kind, n, E, seed, B):
    g = build(kind, n, int(E * 2 * n**3), seed, 0.5, 8)
    return None if g is None else Barrier(g.s, g.d, B)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--E", type=float, default=3.5)
    ap.add_argument("--B", type=int, default=0)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--kinds", default="random,ordered")
    a = ap.parse_args()
    N = 2 * a.n**3
    print(
        f"barrier: build-and-release, a switch also needs the cell's store >= {a.B} (pays only the cost); n {a.n}, E {a.E}",
        flush=True,
    )
    for kind in a.kinds.split(","):
        g = make(kind, a.n, a.E, 11, a.B)
        if g is None:
            print(f"  {kind}: energy too low for this start")
            continue
        T0, t0, rows = g.total(), time.time(), []
        for t in range(1, a.steps + 1):
            rows.append(g.step())
            if t % (a.steps // 4) == 0:
                w = np.array(rows[-(a.steps // 4) :])
                m = np.mean([2 * x.mean() - 1 for x in g.s])
                xi = np.mean([corr_length(x)[0] for x in g.s])
                print(
                    f"  {kind:7s} t {t}: walls {g.bonds() / N:.3f}, stores {(g.d[0].mean() + g.d[1].mean()) / 2:.3f}, |m| {abs(m):.3f}, "
                    f"switches {w[:, 0].mean() / a.n**3:.4f}, releases {w[:, 1].mean() / a.n**3:.4f}, island length {xi:.1f}, "
                    f"conserved {g.total() == T0} | {time.time() - t0:.0f}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
