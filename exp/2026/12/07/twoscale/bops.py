import numpy as np

from big_antenna import HEX
from bloch import bloch, cells

H = np.array(HEX)
DIR = {tuple(h): d for d, h in enumerate(HEX)}
PLAQ = cells()


def cell_ops(m, k):
    N = m**3
    i = np.stack(np.unravel_index(np.arange(N), (m, m, m)), axis=1)

    def idx(p):
        return (p[:, 0] * m + p[:, 1]) * m + p[:, 2]

    def wrap(p):
        q = p % m
        return idx(q), np.exp(1j * ((p - q) @ k))

    C = np.zeros((24 * N, 8 * N), complex)
    for t, (a, b, c, d) in enumerate(PLAQ):
        e2, ph = wrap(i + (H[a] - H[b]) // 2)
        rows = t * N + np.arange(N)
        np.add.at(C, (rows, np.arange(N) * 8 + a), 1)
        np.add.at(C, (rows, e2 * 8 + b), -ph)
        np.add.at(C, (rows, e2 * 8 + c), ph)
        np.add.at(C, (rows, np.arange(N) * 8 + d), -1)
    G = np.zeros((8 * N, 2 * N), complex)
    for d, h in enumerate(H):
        o, ph = wrap(i + (h - 1) // 2)
        G[np.arange(N) * 8 + d, np.arange(N)] -= 1
        np.add.at(G, (np.arange(N) * 8 + d, N + o), ph)
    return C, G, i


def cell_restriction(kc):
    i = np.stack(np.unravel_index(np.arange(27), (3, 3, 3)), axis=1)
    R = np.zeros((8, 216), complex)
    ie = np.rint(i / 3).astype(int)
    for d, h in enumerate(H):
        io = np.floor_divide(i + (h - 1) // 2, 3)
        Hc = 2 * io + 1 - 2 * ie
        for f in range(27):
            R[DIR[tuple(Hc[f])], f * 8 + d] += np.exp(-1j * (ie[f] @ kc))
    S = np.zeros((2, 54), complex)
    S[0, :27] = np.exp(-1j * (ie @ kc))
    S[1, 27:] = np.exp(-1j * (np.floor_divide(i, 3) @ kc))
    return R, S, i


def prolong_k(kc, ec, rho=None):
    Cf, Gf, i = cell_ops(3, kc / 3)
    R, S, _ = cell_restriction(kc)
    A = Cf.conj().T @ Cf + Gf @ Gf.conj().T
    D = Gf.conj().T
    Cons = np.vstack([R, D])
    rhs_c = np.concatenate([ec, np.zeros(54) if rho is None else rho])
    K = np.block([[A, Cons.conj().T], [Cons, np.zeros((Cons.shape[0], Cons.shape[0]))]])
    rhs = np.concatenate([np.zeros(216), rhs_c])
    sol = np.linalg.lstsq(K, rhs, rcond=1e-12)[0]
    return sol[:216], R, Cf, Gf, i
