import argparse
import time

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree


def lattice(R):
    m = int(R) + 2
    g = np.arange(-m, m + 1, dtype=float)
    A = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    P = np.concatenate([A, A + 0.5])
    return P[np.linalg.norm(P, axis=1) <= R]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--R", type=float, default=18.0)
    ap.add_argument("--rc", type=float, default=3.5)
    ap.add_argument("--shrink", type=float, default=0.8)
    ap.add_argument("--k2", type=float, default=0.5)
    a = ap.parse_args()
    t0 = time.time()
    P = lattice(a.R)
    r = np.linalg.norm(P, axis=1)
    tree = cKDTree(P)
    nn = np.array(sorted(tree.query_pairs(np.sqrt(3) / 2 + 1e-6)))
    n2 = np.array(
        sorted(tree.query_pairs(1.0 + 1e-6) - tree.query_pairs(np.sqrt(3) / 2 + 1e-6))
    )
    bonds = np.concatenate([nn, n2])
    L0 = np.linalg.norm(P[bonds[:, 0]] - P[bonds[:, 1]], axis=1)
    k = np.concatenate([np.ones(len(nn)), a.k2 * np.ones(len(n2))])
    core = r < a.rc
    incore = core[bonds[:, 0]] & core[bonds[:, 1]]
    Lt = np.where(incore, a.shrink * L0, L0)
    fixed = r > a.R - 1.0
    free = ~fixed
    fi = np.nonzero(free)[0]
    print(
        f"floor: BCC ball R {a.R} ({len(P)} cells; {len(nn)} nearest + {len(n2)} second bonds), outer shell held (surroundings); core "
        f"r < {a.rc} ({core.sum()} cells) contracts its own bonds to x{a.shrink} (held against its floor); cell size = mean nearest-bond "
        f"length per cell | {time.time() - t0:.0f}s",
        flush=True,
    )

    def energy(xf):
        X = P.copy()
        X[fi] = xf.reshape(-1, 3)
        d = X[bonds[:, 0]] - X[bonds[:, 1]]
        l = np.linalg.norm(d, axis=1)
        e = 0.5 * (k * (l - Lt) ** 2).sum()
        gb = (k * (l - Lt) / l)[:, None] * d
        G = np.zeros_like(X)
        np.add.at(G, bonds[:, 0], gb)
        np.add.at(G, bonds[:, 1], -gb)
        return e, G[fi].ravel()

    res = minimize(
        energy,
        P[fi].ravel(),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 20000, "gtol": 1e-10},
    )
    X = P.copy()
    X[fi] = res.x.reshape(-1, 3)
    ln = np.linalg.norm(X[nn[:, 0]] - X[nn[:, 1]], axis=1) / (np.sqrt(3) / 2)
    size = (
        np.bincount(nn[:, 0], ln, len(P)) + np.bincount(nn[:, 1], ln, len(P))
    ) / np.maximum(np.bincount(nn.ravel(), minlength=len(P)), 1)
    disp = np.linalg.norm(X - P, axis=1)
    print(
        f"  elastic: converged {res.success} ({res.nit} it), energy {res.fun:.4f} | {time.time() - t0:.0f}s"
    )
    shells = np.arange(a.rc + 1, a.R - 2, 1.5)
    row = lambda v: " ".join(
        f"{s:.1f}:{np.mean(v[(r >= s) & (r < s + 1.5)]):+.2e}" for s in shells
    )
    print("    cell size - 1 by radius: " + row(size - 1))
    print("    displacement by radius:  " + row(disp))
    mk = (r > a.rc + 2) & (r < a.R - 3)
    sl = np.polyfit(np.log(r[mk]), np.log(np.maximum(disp[mk], 1e-12)), 1)[0]
    print(
        f"    displacement log-slope {sl:.2f} (centre of dilatation: -2; volume change outside: 0 in an infinite medium)"
    )
    W = sp.csr_matrix(
        (
            np.ones(2 * len(nn)),
            (
                np.concatenate([nn[:, 0], nn[:, 1]]),
                np.concatenate([nn[:, 1], nn[:, 0]]),
            ),
        ),
        shape=(len(P),) * 2,
    )
    deg = np.asarray(W.sum(1)).ravel()
    Lap = (sp.diags(deg) - W).tocsr()
    s = np.ones(len(P))
    s[core] = a.shrink
    fx = core | fixed
    fr = ~fx
    rhs = -Lap[fr][:, fx] @ s[fx]
    s[fr] = spsolve(Lap[fr][:, fr].tocsc(), rhs)
    print(
        f"  counting (each cell's size = mean of its neighbours; core held at the floor x{a.shrink:.2f}, outer shell 1):"
    )
    print("    cell size - 1 by radius: " + row(s - 1))
    sl2 = np.polyfit(np.log(r[mk]), np.log(np.maximum(1 - s[mk], 1e-12)), 1)[0]
    th = (a.shrink - 1) * (1 / r - 1 / a.R) / (1 / a.rc - 1 / a.R)
    print(
        f"    log-slope of the deficit {sl2:.2f}; continuum (1/r - 1/R) form at r 6/10/14: "
        + " ".join(
            f"{(a.shrink - 1) * (1 / x - 1 / a.R) / (1 / a.rc - 1 / a.R):+.3e}"
            for x in (6, 10, 14)
        )
    )


if __name__ == "__main__":
    main()
