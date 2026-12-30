import argparse
import time

import numpy as np

HEX_E = [(a, b, c) for a in (0, -1) for b in (0, -1) for c in (0, -1)]
HEX_O = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]


def roll(a, o):
    return np.roll(a, shift=(-o[0], -o[1], -o[2]), axis=(0, 1, 2))


class Q2R:
    def __init__(self, s0, s1):
        self.s = [s0.astype(np.int8), s1.astype(np.int8)]
        self.t = 0

    def up_nb(self, k):
        other, offs = (1, HEX_E) if k == 0 else (0, HEX_O)
        return sum(roll(self.s[other], o) for o in offs)

    def step(self):
        k = self.t % 2
        flip = self.up_nb(k) == 4
        self.s[k] = np.where(flip, 1 - self.s[k], self.s[k])
        self.t += 1
        return int(flip.sum())

    def energy(self):
        nb = self.up_nb(0)
        return int((np.where(self.s[0] == 1, 8 - nb, nb)).sum())

    def mag(self):
        return float(np.mean([2 * x.mean() - 1 for x in self.s]))


def corr_length(s):
    x = 2 * s.astype(float) - 1
    x = x - x.mean()
    v = (x * x).mean()
    if v == 0:
        return 0.0, []
    c = [
        float(np.mean([(x * np.roll(x, l, axis=ax)).mean() for ax in (0, 1, 2)]) / v)
        for l in range(1, 9)
    ]
    for l, val in enumerate(c, 1):
        if val < np.exp(-1):
            return float(l), c
    return 9.0, c


def make(kind, n, q, rng):
    if kind == "uniform":
        s = [np.ones((n, n, n), np.int8), np.ones((n, n, n), np.int8)]
    elif kind == "slab":
        s = [np.ones((n, n, n), np.int8), np.ones((n, n, n), np.int8)]
        s[0][: n // 2] = 0
        s[1][: n // 2] = 0
    elif kind == "random":
        return [(rng.random((n, n, n)) < q).astype(np.int8) for _ in (0, 1)]
    for k in (0, 1):
        f = rng.random((n, n, n)) < q
        s[k] = np.where(f, 1 - s[k], s[k])
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--kind", default="uniform")
    ap.add_argument("--q", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    g = Q2R(*make(a.kind, a.n, a.q, rng))
    E0 = g.energy()
    nb = 8 * a.n**3
    t0 = time.time()
    flips = []
    for s in range(a.steps):
        flips.append(g.step())
    late = flips[a.steps // 2 :]
    xi = np.mean([corr_length(x)[0] for x in g.s])
    print(
        f"{a.kind:7s} q {a.q:.3f} n {a.n}: energy {E0 / nb:.4f} (conserved {g.energy() == E0}), |m| {abs(g.mag()):.3f}, "
        f"flips per site per tick {np.mean(late) / a.n**3:.4f}, island length {xi:.1f} | {time.time() - t0:.0f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
