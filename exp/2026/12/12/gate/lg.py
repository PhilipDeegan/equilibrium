import argparse
import time

import numpy as np

from gate import HEX_E, HEX_O, SQ, roll, unroll


class LG:
    def __init__(self, n, T=14, floor=1, swap2=False):
        self.n, self.T, self.floor, self.swap2 = n, T, floor, swap2
        self.smask = np.ones(14, bool)
        z = lambda dt: np.zeros((n, n, n), dt)
        self.r = [z(np.int64) + floor, z(np.int64) + floor]
        self.m = [np.zeros((14, n, n, n), bool), np.zeros((14, n, n, n), bool)]
        self.dirs = [
            [(1, o) for o in HEX_E] + [(0, o) for o in SQ],
            [(0, o) for o in HEX_O] + [(1, o) for o in SQ],
        ]
        self.v = [
            np.array(
                [[2 * x + 1 for x in o] for o in HEX_E]
                + [[2 * x for x in o] for o in SQ]
            ),
            np.array(
                [[2 * x - 1 for x in o] for o in HEX_O]
                + [[2 * x for x in o] for o in SQ]
            ),
        ]
        self.idx = []
        for k in (0, 1):
            other = self.v[1 - k]
            self.idx.append(
                [
                    (
                        int(np.where((other == self.v[k][j]).all(1))[0][0])
                        if j < 8
                        else int(np.where((self.v[k] == self.v[k][j]).all(1))[0][0])
                    )
                    for j in range(14)
                ]
            )

    def tables(self):
        bits = np.arange(1 << 14)
        occ = ((bits[:, None] >> np.arange(14)[None]) & 1).astype(np.int64)
        self.tab = []
        stats = []
        for k in (0, 1):
            M = occ.sum(1)
            P = occ @ self.v[k]
            key = (
                M * 10**6
                + (P[:, 0] + 99) * 10**4
                + (P[:, 1] + 99) * 100
                + (P[:, 2] + 99)
            )
            order = np.argsort(key, kind="stable")
            ks = key[order]
            out = bits.copy()
            starts = np.r_[0, np.where(np.diff(ks))[0] + 1, len(ks)]
            n2 = 0
            for a, b in zip(starts[:-1], starts[1:]):
                if b - a == 2:
                    x, y = order[a], order[a + 1]
                    out[x], out[y] = y, x
                    n2 += 1
            self.tab.append(out)
            stats.append(n2)
        return stats

    def pos(self):
        g = np.indices((self.n,) * 3).transpose(1, 2, 3, 0).astype(float)
        return [g, g + 0.5]

    def stream(self):
        new = [np.zeros_like(self.m[0]), np.zeros_like(self.m[1])]
        for k in (0, 1):
            for j, (t, o) in enumerate(self.dirs[k]):
                new[t][self.idx[k][j]] |= unroll(self.m[k][j], o)
        self.m = new

    def collide(self):
        stops = splashes = 0
        for k in (0, 1):
            m = self.m[k]
            M = m.sum(0)
            P = np.tensordot(self.v[k].T, m.astype(np.int64), axes=(1, 0))
            stop = (M >= 2) & (np.abs(P).sum(0) == 0)
            if self.swap2:
                code = (m.astype(np.int64) << np.arange(14)[:, None, None, None]).sum(0)
                new = self.tab[k][code]
                sw = (new != code) & ~stop
                m[:] = np.where(
                    sw[None],
                    ((new[None] >> np.arange(14)[:, None, None, None]) & 1).astype(
                        bool
                    ),
                    m,
                )
                self.swaps = getattr(self, "swaps", 0) + int(sw.sum())
            self.r[k] += np.where(stop, M, 0)
            m &= ~stop[None]
            stops += int(stop.sum())
            free = ~m.any(0)
            sp = (self.r[k] - self.floor >= max(self.T, int(self.smask.sum()))) & free
            m |= sp[None] & self.smask[:, None, None, None]
            self.r[k] -= int(self.smask.sum()) * sp
            splashes += int(sp.sum())
        return stops, splashes

    def step(self):
        self.stream()
        return self.collide()

    def energy(self):
        return int(
            sum(
                self.r[k].sum() - self.floor * self.n**3 + self.m[k].sum()
                for k in (0, 1)
            )
        )

    def momentum(self):
        return sum(
            np.tensordot(self.v[k].T, self.m[k].astype(np.int64), axes=(1, 0))
            .reshape(3, -1)
            .sum(1)
            for k in (0, 1)
        )


def island(field):
    x = field - field.mean()
    v = (x * x).mean()
    if v == 0:
        return 0.0, [1.0]
    ac = [float((x * np.roll(x, l, axis=0)).mean() / v) for l in range(1, 6)]
    return v, ac


def start(g, kind, E, rng):
    n, c = g.n, g.n // 2
    if kind == "rest_random":
        for _ in range(E):
            g.r[rng.integers(2)][tuple(rng.integers(n, size=3))] += 1
    elif kind == "pile":
        g.r[0][c, c, c] += E
    elif kind == "movers":
        placed = 0
        while placed < E:
            k, j = rng.integers(2), rng.integers(14)
            x = tuple(rng.integers(n, size=3))
            if not g.m[k][(j,) + x]:
                g.m[k][(j,) + x] = True
                placed += 1
    elif kind == "half":
        for _ in range(E):
            x = rng.integers(n, size=3)
            x[0] = rng.integers(n // 2)
            g.r[rng.integers(2)][tuple(x)] += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--fill", type=float, default=1.0)
    ap.add_argument("--T", type=int, default=14)
    ap.add_argument("--start", default="rest_random")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--swap2", action="store_true")
    ap.add_argument("--splash", default="all")
    a = ap.parse_args()
    g = LG(a.n, a.T, swap2=a.swap2)
    g.smask = {
        "all": np.ones(14, bool),
        "hex": np.arange(14) < 8,
        "square": np.arange(14) >= 8,
    }[a.splash]
    if a.swap2:
        print(f"  unique-partner collision classes per sublattice: {g.tables()}")
    E = int(a.fill * 2 * a.n**3)
    start(g, a.start, E, np.random.default_rng(5))
    E0, P0 = g.energy(), g.momentum()
    t0 = time.time()
    print(
        f"lattice gas n {a.n}, energy {E0} above floor ({E0 / (2 * a.n**3):.2f} per site), splash {a.splash} at {max(a.T, int(g.smask.sum()))}, start {a.start}",
        flush=True,
    )
    acc = []
    for s in range(1, a.steps + 1):
        st, sp = g.step()
        acc.append((st, sp))
        if s % (a.steps // 8) == 0:
            w = np.array(acc[-(a.steps // 8) :])
            mov = sum(int(g.m[k].sum()) for k in (0, 1))
            rest = np.concatenate([(g.r[k] - g.floor).ravel() for k in (0, 1)])
            v, ac = island(g.r[0].astype(float) + g.m[0].sum(0))
            print(
                f"  t {s}: moving {mov / E0:.3f} of energy, stops/step {w[:, 0].mean():.1f}, splashes/step {w[:, 1].mean():.2f}, "
                f"swaps/step {getattr(g, 'swaps', 0) / s:.1f}, rest excess mean {rest.mean():.2f} max {rest.max()}, fill autocorr lag 1-3 {ac[0]:+.2f} {ac[1]:+.2f} {ac[2]:+.2f} | "
                f"{time.time() - t0:.0f}s",
                flush=True,
            )
    print(
        f"  conserved: energy {g.energy() == E0}, momentum {(g.momentum() == P0).all()}"
    )


if __name__ == "__main__":
    main()
