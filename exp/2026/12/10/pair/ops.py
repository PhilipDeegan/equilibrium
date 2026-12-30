import numpy as np
from scipy.sparse import csr_matrix

from big_antenna import HEX, build

H = np.array(HEX)
DIR = {tuple(h): d for d, h in enumerate(HEX)}


def lattice(n):
    C, r = build(n)
    N = n**3
    i = r // 2
    rows, cols, vals = [], [], []
    for d, h in enumerate(H):
        j = (i + (h - 1) // 2) % n
        o = (j[:, 0] * n + j[:, 1]) * n + j[:, 2]
        b = np.arange(N) * 8 + d
        rows += [b, b]
        cols += [np.arange(N), N + o]
        vals += [-np.ones(N), np.ones(N)]
    G = csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(8 * N, 2 * N),
    )
    return C.tocsr(), G, i


def restriction(nc):
    nf = 3 * nc
    _, _, i = lattice(nf)
    N = nf**3
    rows, cols = [], []
    ie = np.rint(i / 3).astype(int)
    for d, h in enumerate(H):
        j = i + (h - 1) // 2
        io = np.floor_divide(j, 3)
        Hc = 2 * io + 1 - 2 * ie
        assert np.all(np.abs(Hc) == 1)
        dc = np.array([DIR[tuple(x)] for x in Hc])
        iec = ie % nc
        sc = (iec[:, 0] * nc + iec[:, 1]) * nc + iec[:, 2]
        rows.append(sc * 8 + dc)
        cols.append(np.arange(N) * 8 + d)
    R = csr_matrix(
        (np.ones(8 * N), (np.concatenate(rows), np.concatenate(cols))),
        shape=(8 * nc**3, 8 * N),
    )
    iec = np.rint(i / 3).astype(int) % nc
    ioc = np.floor_divide(i, 3) % nc
    se = (iec[:, 0] * nc + iec[:, 1]) * nc + iec[:, 2]
    so = nc**3 + (ioc[:, 0] * nc + ioc[:, 1]) * nc + ioc[:, 2]
    S = csr_matrix(
        (np.ones(2 * N), (np.concatenate([se, so]), np.arange(2 * N))),
        shape=(2 * nc**3, 2 * N),
    )
    return R, S


def prolongation(nc):
    from scipy.sparse import bmat, diags, identity
    from scipy.sparse.linalg import splu

    nf = 3 * nc
    Cf, Gf, i = lattice(nf)
    R, S = restriction(nc)
    N = nf**3
    centre_e = np.all(np.rint(i / 3).astype(int) * 3 == i, axis=1)
    centre_o = np.all(np.floor_divide(i, 3) * 3 + 1 == i, axis=1)
    keep = np.concatenate([~centre_e, ~centre_o])
    D = Gf.T.tocsr()[keep]
    A = (Cf.T @ Cf + Gf @ Gf.T).tocsc()
    K = bmat([[A, R.T, D.T], [R, None, None], [D, None, None]]).tocsc()
    K = (
        K
        + bmat(
            [
                [diags(np.full(A.shape[0], 1e-10)), None, None],
                [None, diags(np.full(R.shape[0], -1e-10)), None],
                [None, None, diags(np.full(D.shape[0], -1e-10))],
            ]
        ).tocsc()
    )
    lu = splu(K)
    nb, nr, nd = A.shape[0], R.shape[0], D.shape[0]

    def P(ec, rho_f=None):
        rhs = np.zeros(nb + nr + nd, dtype=np.result_type(ec, float))
        rhs[nb : nb + nr] = ec
        if rho_f is not None:
            rhs[nb + nr :] = rho_f[keep]
        return lu.solve(rhs)[:nb]

    return P, R, S
