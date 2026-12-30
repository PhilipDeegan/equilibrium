import argparse
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from swap import HEX_E, make


def sizes(g, A, B):
    m = np.concatenate([g.s[0].ravel(), g.s[1].ravel()]) == 1
    keep = m[A] & m[B]
    M = len(m)
    G = coo_matrix((np.ones(keep.sum()), (A[keep], B[keep])), shape=(M, M))
    _, lab = connected_components(G, directed=False)
    _, cnt = np.unique(lab[m], return_counts=True)
    return cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--E", type=float, default=3.0)
    ap.add_argument("--q", type=float, default=0.02)
    ap.add_argument("--settle", type=int, default=16000)
    ap.add_argument("--samples", type=int, default=160)
    ap.add_argument("--gap", type=int, default=200)
    a = ap.parse_args()
    n = a.n
    N = n**3
    i = np.indices((n,) * 3).reshape(3, -1)
    A = np.concatenate([np.arange(N)] * 8)
    B = np.concatenate(
        [
            N
            + np.ravel_multi_index(tuple((i[x] + o[x]) % n for x in range(3)), (n,) * 3)
            for o in HEX_E
        ]
    )
    g = make("random", n, a.E, a.q, 11)
    g.pool = True
    t0 = time.time()
    for _ in range(a.settle):
        g.step()
    K = 8
    c = np.zeros((a.samples, K + 1))
    st = []
    for s in range(a.samples):
        cnt = sizes(g, A, B)
        st.append((g.d[0].sum() + g.d[1].sum()) / (2 * N))
        c[s, :K] = np.bincount(np.minimum(cnt, K + 1), minlength=K + 2)[1 : K + 1]
        c[s, K] = (cnt > K).sum()
        for _ in range(a.gap):
            g.step()
    c = c / (2 * N)
    m, e = c.mean(0), c.std(0) / np.sqrt(a.samples)
    x = m[0] / a.q
    print(
        f"mass action: swap --pool, n {n}, E {a.E}, q {a.q}, settle {a.settle}, {a.samples} samples {a.gap} apart | {time.time() - t0:.0f}s"
    )
    print(
        f"  stores per site {np.mean(st):.4f} (walls {a.E - np.mean(st):.4f}); free fraction {x:.4f}; clusters per site c_k (k = 1..{K}, >{K}): "
        + " ".join(f"{v:.3e}" for v in m)
    )
    print(
        "  K_k = c_k / c_1^k: "
        + " ".join(
            f"k{k} {m[k - 1] / m[0] ** k:.4g} (+-{(e[k - 1] / m[k - 1] + k * e[0] / m[0]) * m[k - 1] / m[0] ** k if m[k - 1] else 0:.2g})"
            for k in range(2, 6)
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
