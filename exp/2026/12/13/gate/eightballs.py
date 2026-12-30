import argparse
import itertools
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from swap import HEX_E, Swap, fill_stores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=int, default=24)
    ap.add_argument("--E", type=float, default=1.0)
    ap.add_argument("--R", type=float, default=7.0)
    ap.add_argument("--steps", type=int, default=150000)
    ap.add_argument("--every", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--single", type=int, default=0)
    ap.add_argument("--jitter", type=float, default=0.0)
    ap.add_argument("--rspread", type=float, default=0.0)
    a = ap.parse_args()
    n = a.a if a.single else 2 * a.a
    c = n / 2
    N = n**3
    P = [
        np.indices((n,) * 3).transpose(1, 2, 3, 0).astype(float) + h for h in (0.0, 0.5)
    ]
    cen = (
        [np.array([c, c, c])]
        if a.single
        else [
            np.array([c + sx * a.a / 2, c + sy * a.a / 2, c + sz * a.a / 2])
            for sx, sy, sz in itertools.product((-1, 1), repeat=3)
        ]
    )
    pc = np.array([c + a.a / 2] * 3) % n if a.single else np.array([c] * 3)
    rj = np.random.default_rng(a.seed + 50)
    cen = [q + rj.uniform(-a.jitter, a.jitter, 3) for q in cen]
    rad = [a.R + rj.uniform(-a.rspread, a.rspread) for _ in cen]
    s = [np.zeros((n,) * 3, int) for _ in (0, 1)]
    for q, rr in zip(cen, rad):
        for k in (0, 1):
            d = ((P[k] - q) + n / 2) % n - n / 2
            s[k] |= (np.linalg.norm(d, axis=-1) <= rr).astype(int)
    g = Swap(s, [np.zeros((n,) * 3), np.zeros((n,) * 3)])
    g.pool = True
    rest = int(a.E * 2 * N) - g.bonds()
    rest -= rest % 2
    g.d = fill_stores(n, rest, 10**9, np.random.default_rng(a.seed))
    T0 = g.total()
    i = np.indices((n,) * 3).reshape(3, -1)
    A = np.concatenate([np.arange(N)] * 8)
    B = np.concatenate(
        [
            N
            + np.ravel_multi_index(tuple((i[x] + o[x]) % n for x in range(3)), (n,) * 3)
            for o in HEX_E
        ]
    )
    Pf = np.concatenate([P[0].reshape(-1, 3), P[1].reshape(-1, 3)])
    dc = np.linalg.norm(((Pf - pc) + n / 2) % n - n / 2, axis=1)
    core = dc <= 3
    print(
        f"{'single ball (periodic images)' if a.single else 'eight balls'}: swap --pool, spacing {a.a} (box {n}), E {a.E}, radius {a.R}{f" +- {a.rspread} (drawn), centres jittered +- {a.jitter}" if a.jitter or a.rspread else ""}, seed {a.seed}; cube centre {pc[0]} is {a.a * np.sqrt(3) / 2:.1f} from each ball centre, "
        f"{a.a * np.sqrt(3) / 2 - a.R:.1f} from each surface",
        flush=True,
    )
    t0 = time.time()
    for t in range(0, a.steps + 1, a.every):
        m = np.concatenate([g.s[0].ravel(), g.s[1].ravel()]) == 1
        keep = m[A] & m[B]
        G = coo_matrix((np.ones(keep.sum()), (A[keep], B[keep])), shape=(2 * N, 2 * N))
        _, lab = connected_components(G, directed=False)
        ids, cnt = np.unique(lab[m], return_counts=True)
        big = ids[cnt >= 50]
        cents, sizes = [], []
        for j in big:
            p = Pf[lab == j]
            ref = p[0]
            dd = ((p - ref) + n / 2) % n - n / 2
            cents.append(ref + dd.mean(0))
            sizes.append(len(p))
        nn = []
        for u in range(len(cents)):
            dmin = min(
                (
                    np.linalg.norm(((cents[u] - cents[v]) + n / 2) % n - n / 2)
                    for v in range(len(cents))
                    if v != u
                ),
                default=0,
            )
            nn.append(dmin)
        en = np.concatenate([(g.d[k] + (8 - g.alike(k)) / 2).ravel() for k in (0, 1)])
        st = np.concatenate([g.d[k].ravel() for k in (0, 1)])
        print(
            f"  t {t:6d}: {len(cents)} bodies (>= 50 sites), sizes {min(sizes) if sizes else 0}-{max(sizes) if sizes else 0} (sum {sum(sizes)}), "
            f"vapour {int(m.sum()) - sum(sizes)} | centroid shift {np.round(((cents[0] - cen[0]) + n / 2) % n - n / 2, 2) if a.single and cents else '-'} | nearest-neighbour {np.mean(nn) if nn else 0:.2f} (min {min(nn) if nn else 0:.2f}) | "
            f"centre: energy {en[core].mean() - a.E:+.3f}, store {st[core].mean():.3f}, minority {m[core].mean():.4f} | conserved {g.total() == T0} | {time.time() - t0:.0f}s",
            flush=True,
        )
        if t < a.steps:
            for _ in range(a.every):
                g.step()


if __name__ == "__main__":
    main()
