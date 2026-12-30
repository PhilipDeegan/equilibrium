import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=True)
def _mv(indptr, indices, data, x, out):
    for i in prange(out.shape[0]):
        s = 0.0 * x[0]
        for k in range(indptr[i], indptr[i + 1]):
            s += data[k] * x[indices[k]]
        out[i] = s


class CSR:
    def __init__(self, M):
        M = M.tocsr()
        self.indptr = M.indptr.astype(np.int64)
        self.indices = M.indices.astype(np.int64)
        self.data = M.data.astype(np.float64)
        self.shape = M.shape

    def __matmul__(self, x):
        out = np.empty(self.shape[0], dtype=x.dtype)
        _mv(self.indptr, self.indices, self.data, x, out)
        return out


@njit(parallel=True, cache=True)
def _link(pe_idx, po_idx, psi, A, q, out_ph, out_cur):
    for b in prange(A.shape[0]):
        ph = np.exp(1j * q * A[b])
        out_ph[b] = ph
        out_cur[b] = (np.conj(psi[po_idx[b]]) * ph * psi[pe_idx[b]]).imag


def accelerate(m):
    m.C = CSR(m.C)
    m.CT = CSR(m.CT)
    m.Pe = CSR(m.Pe)
    m.Po = CSR(m.Po)
    return m


@njit(parallel=True, cache=True)
def _bonds(ev, od, A, p1, p2, q1, q2, k1, k2, CTF, dE, ph1, ph2):
    for b in prange(A.shape[0]):
        e1 = np.exp(1j * q1 * A[b])
        e2 = np.exp(1j * q2 * A[b])
        ph1[b] = e1
        ph2[b] = e2
        j1 = (np.conj(p1[od[b]]) * e1 * p1[ev[b]]).imag
        j2 = (np.conj(p2[od[b]]) * e2 * p2[ev[b]]).imag
        dE[b] = -CTF[b] - 2 * k1 * q1 * j1 - 2 * k2 * q2 * j2


@njit(parallel=True, cache=True)
def _sites(sb, ssgn, ev, od, p1, p2, ph1, ph2, k1, k2, g1, g2, g12, n1, n2, d1, d2):
    for i in prange(p1.shape[0]):
        l1 = 8 * p1[i]
        l2 = 8 * p2[i]
        for j in range(8):
            b = sb[i, j]
            if ssgn[i, j] > 0:
                l1 -= np.conj(ph1[b]) * p1[od[b]]
                l2 -= np.conj(ph2[b]) * p2[od[b]]
            else:
                l1 -= ph1[b] * p1[ev[b]]
                l2 -= ph2[b] * p2[ev[b]]
        r1 = p1[i].real ** 2 + p1[i].imag ** 2
        r2 = p2[i].real ** 2 + p2[i].imag ** 2
        d1[i] = -1j * (k1 * l1 + (g1 * (r1 - n1) + g12 * r2) * p1[i])
        d2[i] = -1j * (k2 * l2 + (g2 * (r2 - n2) + g12 * r1) * p2[i])


@njit(parallel=True, cache=True)
def _axpy(out, x, a, y):
    for i in prange(x.shape[0]):
        out[i] = x[i] + a * y[i]


@njit(parallel=True, cache=True)
def _rk4(x, dt, a, b, c, d):
    for i in prange(x.shape[0]):
        x[i] = x[i] + dt / 6 * (a[i] + 2 * b[i] + 2 * c[i] + d[i])


def accelerate2(m):
    Cc, CTc = CSR(m.C), CSR(m.CT)
    ev, od = m.ev.astype(np.int64), m.od.astype(np.int64)
    S = 2 * m.N
    sb = np.zeros((S, 8), np.int64)
    ssgn = np.zeros((S, 8), np.int64)
    fill = np.zeros(S, np.int64)
    for b in range(ev.shape[0]):
        for site, sg in ((ev[b], 1), (od[b], -1)):
            sb[site, fill[site]] = b
            ssgn[site, fill[site]] = sg
            fill[site] += 1
    assert (fill == 8).all()
    nb = ev.shape[0]
    buf = dict(ph1=np.empty(nb, complex), ph2=np.empty(nb, complex))

    def rhs(A, E, p1, p2):
        CTF = CTc @ (Cc @ A)
        dE = np.empty(nb)
        _bonds(
            ev,
            od,
            A,
            p1,
            p2,
            m.q,
            m.q2,
            m.kappa,
            m.kappa2,
            CTF,
            dE,
            buf["ph1"],
            buf["ph2"],
        )
        d1 = np.empty_like(p1)
        d2 = np.empty_like(p2)
        _sites(
            sb,
            ssgn,
            ev,
            od,
            p1,
            p2,
            buf["ph1"],
            buf["ph2"],
            m.kappa,
            m.kappa2,
            m.g,
            m.g2,
            m.g12,
            m.n0,
            m.n2,
            d1,
            d2,
        )
        return E.copy(), dE, d1, d2

    def step(A, E, p1, p2, dt):
        y = (A, E, p1, p2)
        k1 = rhs(*y)
        tmp = [np.empty_like(v) for v in y]
        for v, t, k in zip(y, tmp, k1):
            _axpy(t, v, 0.5 * dt, k)
        k2 = rhs(*tmp)
        for v, t, k in zip(y, tmp, k2):
            _axpy(t, v, 0.5 * dt, k)
        k3 = rhs(*tmp)
        for v, t, k in zip(y, tmp, k3):
            _axpy(t, v, dt, k)
        k4 = rhs(*tmp)
        out = [v.copy() for v in y]
        for o, a, b, c, d in zip(out, k1, k2, k3, k4):
            _rk4(o, dt, a, b, c, d)
        return tuple(out)

    m.rhs = rhs
    m.step = step
    return m
