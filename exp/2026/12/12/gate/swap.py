import argparse
import time

import numpy as np

from gate import HEX_E, HEX_O, SQ, roll, unroll


class Swap:
    def __init__(self, n, ties="none", floor=1):
        self.n, self.ties, self.floor = n, ties, floor
        self.s = [
            np.full((n, n, n), floor, np.int64),
            np.full((n, n, n), floor, np.int64),
        ]
        self.dirs = [
            [(1, o) for o in HEX_E] + [(0, o) for o in SQ],
            [(0, o) for o in HEX_O] + [(1, o) for o in SQ],
        ]
        self.back = [
            [self.dirs[t].index((k, tuple(-x for x in o))) for t, o in self.dirs[k]]
            for k in (0, 1)
        ]

    def step(self):
        d, pref = [], []
        for k in (0, 1):
            nb = np.stack([roll(self.s[t], o) for t, o in self.dirs[k]])
            dk = self.s[k][None] - nb
            a = np.abs(dk)
            if self.ties == "context":
                nsum = [
                    sum(roll(self.s[u], q) for u, q in self.dirs[t]) for t in (0, 1)
                ]
                ctx = np.stack([roll(nsum[t], o) for t, o in self.dirs[k]])
                a = a * 1000000 + np.where(dk > 0, -ctx, ctx) + 500000
                a = np.where(np.abs(dk) >= 1, a, 0)
            best = a.max(0)
            cnt = (a == best[None]).sum(0)
            ch = a.argmax(0)
            ok = (best >= 1) & ((cnt == 1) | (self.ties == "first"))
            d.append(dk)
            pref.append(np.where(ok, ch, -1))
        give = [np.zeros_like(self.s[0]), np.zeros_like(self.s[1])]
        pairs = 0
        for k in (0, 1):
            for j, (t, o) in enumerate(self.dirs[k]):
                mine = pref[k] == j
                theirs = roll(pref[t], o) == self.back[k][j]
                m = mine & theirs & (d[k][j] > 0)
                amt = np.where(m, (d[k][j] + 1) // 2, 0)
                give[k] -= amt
                give[t] += unroll(amt, o)
                pairs += int(m.sum())
        for k in (0, 1):
            self.s[k] += give[k]
        return pairs

    def total(self):
        return int(self.s[0].sum() + self.s[1].sum())


def report(w, label):
    e = w.s[0].astype(float) - w.floor
    o = w.s[1].astype(float) - w.floor
    vals, cnts = np.unique(
        np.concatenate([w.s[0].ravel(), w.s[1].ravel()]), return_counts=True
    )
    top = ", ".join(f"{v}:{c}" for v, c in zip(vals[:6], cnts[:6]))
    return f"{label} sublattice means ev {e.mean():.3f} od {o.mean():.3f}, levels {top}{' ...' if len(vals) > 6 else ''}"


def start(w, kind, E, rng):
    n = w.n
    c = n // 2
    if kind == "random":
        for _ in range(E):
            k = rng.integers(2)
            w.s[k][tuple(rng.integers(n, size=3))] += 1
    elif kind == "pile":
        w.s[0][c, c, c] += E
    elif kind == "twopiles":
        w.s[0][c - n // 4, c, c] += E // 2
        w.s[0][c + n // 4, c, c] += E - E // 2
    elif kind == "pile_rough":
        w.s[0][c, c, c] += E - E // 4
        for _ in range(E // 4):
            k = rng.integers(2)
            w.s[k][tuple(rng.integers(n, size=3))] += 1
    elif kind == "stagger":
        idx = rng.permutation(n**3)[:E]
        w.s[0].ravel()[idx] += 1
    elif kind == "half":
        flat = np.arange(n**3).reshape(n, n, n)[: n // 2].ravel()
        idx = rng.permutation(flat)[: E // 2]
        w.s[0].ravel()[idx] += 1
        w.s[1].ravel()[idx] += 1
        w.s[0].ravel()[rng.permutation(flat)[: E - 2 * (E // 2)]] += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--E", type=int, default=2048)
    ap.add_argument("--ties", default="none")
    ap.add_argument("--start", default="random")
    ap.add_argument("--steps", type=int, default=2000)
    a = ap.parse_args()
    rng = np.random.default_rng(3)
    w = Swap(a.n, a.ties)
    start(w, a.start, a.E, rng)
    T0 = w.total()
    t0 = time.time()
    print(
        f"swap n {a.n}, energy {a.E} above floor ({a.E / (2 * a.n**3):.3f} per site), start {a.start}, ties {a.ties}",
        flush=True,
    )
    print("  " + report(w, "t 0:"))
    hist, snaps = [], {}
    for s in range(1, a.steps + 1):
        p = w.step()
        hist.append(p)
        if s in (a.steps - 2, a.steps - 1, a.steps):
            snaps[s] = [x.copy() for x in w.s]
        if s % (a.steps // 5) == 0:
            print(
                f"  t {s}: swapping pairs {p} (mean last {a.steps // 5}: {np.mean(hist[-(a.steps // 5):]):.1f}), {report(w, '')} | {time.time() - t0:.0f}s",
                flush=True,
            )
    A, B, C = snaps[a.steps - 2], snaps[a.steps - 1], snaps[a.steps]
    ch1 = sum(int((A[k] != B[k]).sum()) for k in (0, 1))
    per2 = sum(int((A[k] == C[k]).all()) for k in (0, 1)) == 2
    print(
        f"  end: conserved {w.total() == T0}; sites changing per step {ch1}; state repeats with period 2: {per2}"
    )


if __name__ == "__main__":
    main()
