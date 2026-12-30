import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "12" / "12" / "gate"))

from creutz import fill_stores
from creutz3 import HEX_E, Release
from q2r import roll


def neg(o):
    return tuple(-x for x in o)


class Swap(Release):
    carry = False
    level = False
    pool = False

    def exchange(self, o, cls):
        n = self.s[0].shape[0]
        i = np.indices((n,) * 3)
        sel = ((i[0] % 2) == cls[0]) & ((i[1] % 2) == cls[1]) & ((i[2] % 2) == cls[2])
        a0, a1 = self.alike(0), self.alike(1)
        sb = roll(self.s[1], o)
        db = roll(self.d[1], o)
        ab = roll(a1, o)
        ca = 2 * a0 - 7
        cb = 2 * ab - 7
        pa, pb = (db, self.d[0]) if self.carry else (self.d[0], db)
        T = pa + pb - ca - cb
        ok = (
            sel
            & (self.s[0] != sb)
            & ((T >= 0) if self.pool else ((pa >= ca) & (pb >= cb)))
        )
        na = np.minimum(np.maximum(pa - ca, 0), T)
        s0 = self.s[0].copy()
        self.s[0] = np.where(ok, sb, self.s[0])
        nb = np.where(ok, s0, sb)
        self.d[0], ndb = np.where(ok, na, self.d[0]), np.where(ok, T - na, db)
        if self.level:
            da, dbb = self.d[0], ndb
            mv = (sel & ~ok) * (np.sign(da - dbb) * (np.abs(da - dbb) >= 2))
            self.d[0], ndb = da - mv, dbb + mv
        self.s[1] = roll(nb, neg(o)).astype(np.int8)
        self.d[1] = roll(ndb, neg(o))
        return int(ok.sum())

    def step(self):
        k = self.t % 2
        tp = self.topple(k)
        c = (self.t // 8) % 8
        sw = self.exchange(HEX_E[self.t % 8], (c >> 2 & 1, c >> 1 & 1, c & 1))
        self.t += 1
        return sw, tp


def make(kind, n, E, q, seed):
    rng = np.random.default_rng(seed)
    if kind == "random":
        s = [(rng.random((n,) * 3) < q).astype(int) for _ in (0, 1)]
    else:
        s = [np.zeros((n,) * 3, int), np.zeros((n,) * 3, int)]
        w = int(round(q * n))
        for k in (0, 1):
            s[k][:w] = 1
    g = Swap(s, [np.zeros((n,) * 3), np.zeros((n,) * 3)])
    rest = int(E * 2 * n**3) - g.bonds()
    if rest < 0:
        return None
    rest -= rest % 2
    if rest:
        g.d = fill_stores(n, rest, 10**9, rng)
    return g


def census(g):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = g.s[0].shape[0]
    N = n**3
    i = np.indices((n,) * 3).reshape(3, -1)
    A, B = [], []
    for o in HEX_E:
        A.append(np.arange(N))
        B.append(
            N
            + np.ravel_multi_index(tuple((i[x] + o[x]) % n for x in range(3)), (n,) * 3)
        )
    A, B = np.concatenate(A), np.concatenate(B)
    m = np.concatenate([g.s[0].ravel(), g.s[1].ravel()]) == 1
    keep = m[A] & m[B]
    G = coo_matrix((np.ones(keep.sum()), (A[keep], B[keep])), shape=(2 * N, 2 * N))
    _, lab = connected_components(G, directed=False)
    ids, cnt = np.unique(lab[m], return_counts=True)
    size = np.zeros(lab.max() + 1, np.int64)
    size[ids] = cnt
    sz = size[lab[m]]
    return (
        m.sum(),
        (sz == 1).sum(),
        ((sz >= 2) & (sz <= 7)).sum(),
        ((sz >= 8) & (sz < 0.5 * m.sum())).sum(),
        (sz >= 0.5 * m.sum()).sum(),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--E", type=float, default=2.0)
    ap.add_argument("--q", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--kinds", default="random,slab")
    ap.add_argument("--carry", type=int, default=0)
    ap.add_argument("--level", type=int, default=0)
    ap.add_argument("--pool", type=int, default=0)
    a = ap.parse_args()
    N = 2 * a.n**3
    print(
        f"swap: unlike hex neighbours exchange states if each store covers its own wall change; stores topple at 8; "
        f"n {a.n}, E {a.E}, minority q {a.q}, stores travel with the state {bool(a.carry)}, non-swapping pairs level stores {bool(a.level)}, pair pools its stores {bool(a.pool)}",
        flush=True,
    )
    for kind in a.kinds.split(","):
        g = make(kind, a.n, a.E, a.q, 11)
        if g is not None:
            g.carry, g.level, g.pool = bool(a.carry), bool(a.level), bool(a.pool)
        if g is None:
            print(f"  {kind}: energy too low for this start")
            continue
        T0, M0, t0, rows = g.total(), int(g.s[0].sum() + g.s[1].sum()), time.time(), []
        for t in range(1, a.steps + 1):
            rows.append(g.step())
            if t % (a.steps // 4) == 0:
                w = np.array(rows[-(a.steps // 4) :])
                M, f1, f2, f3, f4 = census(g)
                print(
                    f"  {kind:6s} t {t}: walls {g.bonds() / N:.3f}, stores {(g.d[0].mean() + g.d[1].mean()) / 2:.3f}, swaps {w[:, 0].mean() / a.n**3:.4f}, "
                    f"releases {w[:, 1].mean() / a.n**3:.4f} | minority in: single {f1 / M:.3f}, 2-7 {f2 / M:.3f}, 8+ {f3 / M:.3f}, largest-half {f4 / M:.3f} | "
                    f"conserved E {g.total() == T0} count {int(g.s[0].sum() + g.s[1].sum()) == M0} | {time.time() - t0:.0f}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
