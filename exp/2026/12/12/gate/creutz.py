import argparse
import copy
import time

import numpy as np

from q2r import corr_length, roll

HEX_E = [(a, b, c) for a in (0, -1) for b in (0, -1) for c in (0, -1)]
HEX_O = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]


class Creutz:
    def __init__(self, s, d, cap):
        self.s = [x.astype(np.int8) for x in s]
        self.d = [x.astype(np.int64) for x in d]
        self.cap, self.t = cap, 0

    def alike(self, k):
        other, offs = (1, HEX_E) if k == 0 else (0, HEX_O)
        up = sum(roll(self.s[other], o).astype(np.int64) for o in offs)
        return np.where(self.s[k] == 1, up, 8 - up)

    def step(self):
        k = self.t % 2
        cost = 2 * self.alike(k) - 8
        nd = self.d[k] - cost
        flip = (nd >= 0) & (nd <= self.cap)
        self.s[k] = np.where(flip, 1 - self.s[k], self.s[k])
        self.d[k] = np.where(flip, nd, self.d[k])
        self.t += 1
        return int(flip.sum())

    def bonds(self):
        return int((8 - self.alike(0)).sum())

    def total(self):
        return self.bonds() + int(self.d[0].sum() + self.d[1].sum())


def fill_stores(n, amount, cap, rng):
    d = [np.zeros((n, n, n), np.int64), np.zeros((n, n, n), np.int64)]
    left = amount // 2
    while left > 0:
        k = int(rng.integers(2))
        idx = tuple(rng.integers(n, size=3))
        if d[k][idx] + 2 <= cap:
            d[k][idx] += 2
            left -= 1
    return d


def make(kind, n, target, cap, rng, q=0.5):
    if kind == "ordered":
        s = [np.ones((n, n, n)), np.ones((n, n, n))]
    elif kind == "slab":
        s = [np.ones((n, n, n)), np.ones((n, n, n))]
        s[0][: n // 2] = 0
        s[1][: n // 2] = 0
    else:
        s = [(rng.random((n, n, n)) < q).astype(int) for _ in (0, 1)]
    g = Creutz(s, [np.zeros((n, n, n)), np.zeros((n, n, n))], cap)
    rest = target - g.bonds()
    rest -= rest % 2
    if rest < 0:
        return None
    g.d = fill_stores(n, rest, cap, rng)
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--q", type=float, default=0.5)
    ap.add_argument("--cap", type=int, default=8)
    ap.add_argument("--steps", type=int, default=4000)
    a = ap.parse_args()
    rng = np.random.default_rng(11)
    s = [
        (np.random.default_rng(11).random((a.n, a.n, a.n)) < a.q).astype(int)
        for _ in (0, 1)
    ]
    target = Creutz(s, [np.zeros_like(s[0]), np.zeros_like(s[1])], a.cap).bonds()
    N = 2 * a.n**3
    print(
        f"Creutz (switch if the cell's store, capacity {a.cap}, covers the cost) n {a.n}: total energy {target / N:.3f} per site "
        f"(= random start q {a.q}, empty stores)"
    )
    for kind in ("random", "ordered", "slab"):
        g = (
            Creutz(s, [np.zeros_like(s[0]), np.zeros_like(s[1])], a.cap)
            if kind == "random"
            else make(kind, a.n, target, a.cap, np.random.default_rng(11), a.q)
        )
        if g is None:
            print(f"  {kind}: cannot reach this energy")
            continue
        T0 = g.total()
        t0 = time.time()
        fl = [g.step() for _ in range(a.steps)]
        xi = np.mean([corr_length(x)[0] for x in g.s])
        m = np.mean([2 * x.mean() - 1 for x in g.s])
        print(
            f"  {kind:7s}: walls {g.bonds() / N:.3f}, stores {(g.d[0].mean() + g.d[1].mean()) / 2:.3f} per site, |m| {abs(m):.3f}, "
            f"switches per site per tick {np.mean(fl[a.steps // 2:]) / a.n**3:.4f}, island length {xi:.1f}, conserved {g.total() == T0} "
            f"| {time.time() - t0:.0f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
