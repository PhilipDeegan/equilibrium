import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from ops import H, lattice


class Ops:
    def __init__(self, n):
        self.n = n
        C, G, i = lattice(n)
        N = n**3
        self.N, self.C, self.CT = N, C, C.T.tocsr()
        Gc = G.tocoo()
        ev = np.zeros(8 * N, int)
        od = np.zeros(8 * N, int)
        ev[Gc.row[Gc.data < 0]] = Gc.col[Gc.data < 0]
        od[Gc.row[Gc.data > 0]] = Gc.col[Gc.data > 0]
        self.ev, self.od, self.i = ev, od, i
        pos = np.concatenate([i.astype(float), i + 0.5])
        self.pos = pos
        d = np.tile(H / 2, (N, 1)).astype(float)
        self.d = d
        b = np.arange(8 * N)
        rows = np.concatenate(
            [
                np.repeat(3 * ev, 3) + np.tile([0, 1, 2], 8 * N),
                np.repeat(3 * od, 3) + np.tile([0, 1, 2], 8 * N),
            ]
        )
        cols = np.concatenate([np.repeat(b, 3), np.repeat(b, 3)])
        vals = np.concatenate([0.5 * d.ravel(), 0.5 * d.ravel()])
        self.U = csr_matrix((vals, (rows, cols)), shape=(6 * N, 8 * N))
        self.P = csr_matrix((0.5 * vals, (cols, rows)), shape=(8 * N, 6 * N))
        mid = (pos[ev] + d / 2) % n
        Cc = C.tocsr()
        npl = C.shape[0]
        a = np.zeros((npl, 3))
        for k in range(npl):
            s, e = Cc.indptr[k], Cc.indptr[k + 1]
            bb, sg = Cc.indices[s:e], Cc.data[s:e]
            m = mid[bb]
            m = m[0] + ((m - m[0] + n / 2) % n - n / 2)
            a[k] = 0.5 * np.sum(np.cross(m, sg[:, None] * d[bb]), axis=0)
        self.a = a
        inc = (abs(G).T @ abs(C).T).tocoo()
        s_, p_ = inc.row, inc.col
        M = np.zeros((2 * N, 3, 3))
        np.add.at(M, s_, a[p_][:, :, None] * a[p_][:, None, :])
        Mi = np.linalg.inv(M)
        w = np.einsum("kij,kj->ki", Mi[s_], a[p_])
        self.W = (
            csr_matrix(
                (
                    w.ravel(),
                    ((3 * s_)[:, None] + np.arange(3)).ravel(),
                    np.repeat(p_, 3),
                ),
                shape=(6 * N, npl),
            )
            if False
            else coo_matrix(
                (
                    w.ravel(),
                    (((3 * s_)[:, None] + np.arange(3)).ravel(), np.repeat(p_, 3)),
                ),
                shape=(6 * N, npl),
            ).tocsr()
        )
        self.WT = self.W.T.tocsr()
        self.UT = self.U.T.tocsr()
        self.PT = self.P.T.tocsr()

    def u(self, A):
        return (self.U @ A).reshape(-1, 3)

    def w(self, A):
        return (self.W @ (self.C @ A)).reshape(-1, 3)


class Rule:
    def __init__(self, ops, kind="lin", gamma=0.0, cap=np.inf):
        self.o, self.kind, self.g, self.cap = ops, kind, gamma, cap

    def h(self, L):
        x = (L * L).sum(1) / self.cap**2
        h = 1 / np.sqrt(1 + x)
        return h, -0.5 * h**3 / self.cap**2

    def parts(self, A):
        o = self.o
        w = o.w(A)
        if self.kind == "adv":
            a = o.u(A)
        else:
            a = (o.W @ (o.C @ (o.P @ w.ravel()))).reshape(-1, 3)
        return w, a

    def L(self, A):
        w, a = self.parts(A)
        return np.cross(a, w) if self.kind == "adv" else np.cross(w, a)

    def M(self, A):
        L = self.L(A)
        return self.o.P @ (L * self.h(L)[0][:, None]).ravel()

    def gradX(self, A, X):
        o = self.o
        w, a = self.parts(A)
        L = np.cross(a, w) if self.kind == "adv" else np.cross(w, a)
        h, dh = self.h(L)
        lam = (o.PT @ X).reshape(-1, 3)
        lam = h[:, None] * lam + 2 * dh[:, None] * (lam * L).sum(1)[:, None] * L
        if self.kind == "adv":
            return o.UT @ np.cross(w, lam).ravel() + o.CT @ (
                o.WT @ np.cross(lam, a).ravel()
            )
        Gw = np.cross(a, lam).ravel() + o.PT @ (
            o.CT @ (o.WT @ np.cross(lam, w).ravel())
        )
        return o.CT @ (o.WT @ Gw)

    def rhs(self, A, Pi):
        o, g = self.o, self.g
        B = o.C @ A
        dPi = -(o.CT @ B)
        dA = Pi.copy()
        if self.kind in ("adv", "lamb2"):
            dA += g * self.M(A)
            dPi -= g * self.gradX(A, Pi)
        elif self.kind == "leak":
            dA += g * (o.P @ np.cross((o.U @ Pi).reshape(-1, 3), o.w(A)).ravel())
        return dA, dPi

    def energy(self, A, Pi):
        B = self.o.C @ A
        e = 0.5 * Pi @ Pi + 0.5 * B @ B
        if self.kind in ("adv", "lamb2"):
            e += self.g * Pi @ self.M(A)
        return e

    def step(self, A, Pi, dt):
        k1 = self.rhs(A, Pi)
        k2 = self.rhs(A + 0.5 * dt * k1[0], Pi + 0.5 * dt * k1[1])
        k3 = self.rhs(A + 0.5 * dt * k2[0], Pi + 0.5 * dt * k2[1])
        k4 = self.rhs(A + dt * k3[0], Pi + dt * k3[1])
        return (
            A + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
            Pi + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]),
        )
