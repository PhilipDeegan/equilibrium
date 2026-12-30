import argparse
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from swap import HEX_E, Swap, fill_stores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=56)
    ap.add_argument("--E", type=float, default=2.0)
    ap.add_argument("--R", type=float, default=5.0)
    ap.add_argument("--gap", type=float, default=4.0)
    ap.add_argument("--one", type=int, default=0)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    n, c = a.n, a.n / 2
    N = n**3
    P = [
        np.indices((n,) * 3).transpose(1, 2, 3, 0).astype(float) + h for h in (0.0, 0.5)
    ]
    h = a.R + a.gap / 2
    cen = [np.array([c - h, c, c]), np.array([c + h, c, c])][: 1 if a.one else 2]
    s = [np.zeros((n,) * 3, int) for _ in (0, 1)]
    for q in cen:
        for k in (0, 1):
            s[k] |= (np.linalg.norm(P[k] - q, axis=-1) <= a.R).astype(int)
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
    print(
        f"two balls: swap --pool, n {n}, E {a.E}, radius {a.R}, surface gap {a.gap} (centres {2 * h:.1f} apart, images {n - 2 * h:.1f}), seed {a.seed}",
        flush=True,
    )
    t0 = time.time()
    for t in range(0, a.steps + 1, a.every):
        m = np.concatenate([g.s[0].ravel(), g.s[1].ravel()]) == 1
        keep = m[A] & m[B]
        G = coo_matrix((np.ones(keep.sum()), (A[keep], B[keep])), shape=(2 * N, 2 * N))
        _, lab = connected_components(G, directed=False)
        ids, cnt = np.unique(lab[m], return_counts=True)
        top = ids[np.argsort(cnt)[::-1][: len(cen)]]
        rows = []
        for j in top:
            p = Pf[lab == j]
            rows.append((p[:, 0].mean(), (lab == j).sum()))
        rows.sort()
        sep = rows[-1][0] - rows[0][0] if len(rows) > 1 else 0.0
        mid = (
            (Pf[:, 0] > c - 1)
            & (Pf[:, 0] < c + 1)
            & (np.abs(Pf[:, 1] - c) < 3)
            & (np.abs(Pf[:, 2] - c) < 3)
        )
        en = np.concatenate([(g.d[k] + (8 - g.alike(k)) / 2).ravel() for k in (0, 1)])
        print(
            f"  t {t:6d}: x "
            + " ".join(f"{x:6.2f}" for x, _ in rows)
            + f" | centre separation {sep:6.2f} | sizes "
            + " ".join(f"{z}" for _, z in rows)
            + f" | energy midway {en[mid].mean():.3f} vs mean {en.mean():.3f} | conserved {g.total() == T0} | {time.time() - t0:.0f}s",
            flush=True,
        )
        if t < a.steps:
            for _ in range(a.every):
                g.step()


if __name__ == "__main__":
    main()
