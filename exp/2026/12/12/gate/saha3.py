import argparse
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from creutz3 import HEX_E, build

CLS = [(1, 1), (2, 3), (4, 15), (16, 63), (64, 255), (256, 10**9)]


def edges(n):
    i = np.indices((n,) * 3).reshape(3, -1)
    N = n**3
    a, b = [], []
    for o in HEX_E:
        j = np.ravel_multi_index(tuple((i[x] + o[x]) % n for x in range(3)), (n,) * 3)
        a.append(np.arange(N))
        b.append(N + j)
    return np.concatenate(a), np.concatenate(b)


def clusters(minor, A, B):
    keep = minor[A] & minor[B]
    M = len(minor)
    g = coo_matrix((np.ones(keep.sum()), (A[keep], B[keep])), shape=(M, M))
    _, lab = connected_components(g, directed=False)
    lab = np.where(minor, lab, -1)
    ids, cnt = np.unique(lab[minor], return_counts=True)
    size = np.zeros(lab.max() + 2, np.int64)
    size[ids] = cnt
    return lab, size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--E", type=float, default=3.5)
    ap.add_argument("--settle", type=int, default=3000)
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--gap", type=int, default=50)
    a = ap.parse_args()
    n, M = a.n, 2 * a.n**3
    A, B = edges(n)
    g = build("random", n, int(a.E * M), 11, 0.5, 8)
    t0 = time.time()
    for _ in range(a.settle):
        g.step()
    frac = np.zeros(len(CLS))
    num = np.zeros(len(CLS))
    keep = np.zeros(len(CLS))
    seen = np.zeros(len(CLS))
    mfr = []
    for _ in range(a.samples):
        s = np.concatenate([g.s[0].ravel(), g.s[1].ravel()])
        maj = int(s.mean() >= 0.5)
        minor = s != maj
        mfr.append(minor.mean())
        lab, size = clusters(minor, A, B)
        sz = size[lab[minor]]
        for c, (lo, hi) in enumerate(CLS):
            sel = (sz >= lo) & (sz <= hi)
            frac[c] += sel.sum() / max(minor.sum(), 1)
            num[c] += ((size >= lo) & (size <= hi)).sum() / M
        for _ in range(a.gap):
            g.step()
        s2 = np.concatenate([g.s[0].ravel(), g.s[1].ravel()])
        still = (s2 != maj)[minor]
        for c, (lo, hi) in enumerate(CLS):
            sel = (sz >= lo) & (sz <= hi)
            keep[c] += still[sel].sum()
            seen[c] += sel.sum()
    S = a.samples
    print(
        f"E {a.E}: n {n}, settle {a.settle}, {S} samples {a.gap} ticks apart | minority fraction {np.mean(mfr):.4f} | {time.time() - t0:.0f}s"
    )
    print(
        "  class (sites)          "
        + " ".join(f"{f'{lo}-{hi}' if hi < 10**9 else f'{lo}+':>9s}" for lo, hi in CLS)
    )
    print("  share of minority      " + " ".join(f"{x / S:9.3f}" for x in frac))
    print("  clusters per 1e4 sites " + " ".join(f"{1e4 * x / S:9.2f}" for x in num))
    print(
        f"  still minority +{a.gap:<4d}  "
        + " ".join(f"{k / s if s else float('nan'):9.3f}" for k, s in zip(keep, seen)),
        flush=True,
    )


if __name__ == "__main__":
    main()
