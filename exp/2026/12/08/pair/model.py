import numpy as np
from scipy.sparse import csr_matrix

from ops import lattice


class PairGauge:
    def __init__(self, n, kappa=1.0, g=0.1, n0=1.0, q=0.0):
        self.n, self.kappa, self.g, self.n0, self.q = n, kappa, g, n0, q
        C, G, i = lattice(n)
        self.C, self.CT, self.G, self.i = C, C.T.tocsr(), G, i
        N = n**3
        self.N = N
        Gc = G.tocoo()
        ev = np.zeros(8 * N, int)
        od = np.zeros(8 * N, int)
        ev[Gc.row[Gc.data < 0]] = Gc.col[Gc.data < 0]
        od[Gc.row[Gc.data > 0]] = Gc.col[Gc.data > 0]
        self.ev, self.od = ev, od
        b = np.arange(8 * N)
        self.Pe = csr_matrix((np.ones(8 * N), (ev, b)), shape=(2 * N, 8 * N))
        self.Po = csr_matrix((np.ones(8 * N), (od, b)), shape=(2 * N, 8 * N))

    def rhs(self, A, E, psi):
        k, g, q = self.kappa, self.g, self.q
        ph = np.exp(1j * q * A)
        pe, po = psi[self.ev], psi[self.od]
        link = np.conj(po) * ph * pe
        dA = E
        dE = -(self.CT @ (self.C @ A)) - 2 * k * q * link.imag
        lap = 8 * psi - self.Pe @ (np.conj(ph) * po) - self.Po @ (ph * pe)
        dpsi = -1j * (k * lap + g * (np.abs(psi) ** 2 - self.n0) * psi)
        return dA, dE, dpsi

    def step(self, A, E, psi, dt):
        k1 = self.rhs(A, E, psi)
        k2 = self.rhs(
            A + 0.5 * dt * k1[0], E + 0.5 * dt * k1[1], psi + 0.5 * dt * k1[2]
        )
        k3 = self.rhs(
            A + 0.5 * dt * k2[0], E + 0.5 * dt * k2[1], psi + 0.5 * dt * k2[2]
        )
        k4 = self.rhs(A + dt * k3[0], E + dt * k3[1], psi + dt * k3[2])
        A = A + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        E = E + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        psi = psi + dt / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        return A, E, psi

    def energy(self, A, E, psi):
        ph = np.exp(1j * self.q * A)
        hop = np.abs(psi[self.od] - ph * psi[self.ev]) ** 2
        return (
            0.5 * E @ E
            + 0.5 * np.sum((self.C @ A) ** 2)
            + self.kappa * hop.sum()
            + 0.5 * self.g * np.sum((np.abs(psi) ** 2 - self.n0) ** 2)
        )

    def gauss(self, E, psi):
        return self.G.T @ E - self.q * 2 * self.kappa * 0 + 0 * psi.real

    def sites(self):
        n = self.n
        ie = self.i.astype(float)
        return np.concatenate([ie, ie + 0.5])
