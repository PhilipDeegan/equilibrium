import numpy as np

from model import PairGauge


class TwoPair(PairGauge):
    def __init__(
        self,
        n,
        kappa=1.0,
        g=0.1,
        n0=1.0,
        q=0.0,
        kappa2=1.0,
        g2=0.1,
        n2=1.0,
        q2=0.0,
        g12=0.2,
    ):
        super().__init__(n, kappa=kappa, g=g, n0=n0, q=q)
        self.kappa2, self.g2, self.n2, self.q2, self.g12 = kappa2, g2, n2, q2, g12

    def _hop(self, psi, k, q, A):
        ph = np.exp(1j * q * A)
        pe, po = psi[self.ev], psi[self.od]
        lap = 8 * psi - self.Pe @ (np.conj(ph) * po) - self.Po @ (ph * pe)
        return k * lap, (np.conj(po) * ph * pe).imag

    def rhs(self, A, E, p1, p2):
        h1, j1 = self._hop(p1, self.kappa, self.q, A)
        h2, j2 = self._hop(p2, self.kappa2, self.q2, A)
        r1, r2 = np.abs(p1) ** 2, np.abs(p2) ** 2
        d1 = -1j * (h1 + (self.g * (r1 - self.n0) + self.g12 * r2) * p1)
        d2 = -1j * (h2 + (self.g2 * (r2 - self.n2) + self.g12 * r1) * p2)
        dE = (
            -(self.CT @ (self.C @ A))
            - 2 * self.kappa * self.q * j1
            - 2 * self.kappa2 * self.q2 * j2
        )
        return E, dE, d1, d2

    def step(self, A, E, p1, p2, dt):
        y = (A, E, p1, p2)
        k1 = self.rhs(*y)
        k2 = self.rhs(*(a + 0.5 * dt * b for a, b in zip(y, k1)))
        k3 = self.rhs(*(a + 0.5 * dt * b for a, b in zip(y, k2)))
        k4 = self.rhs(*(a + dt * b for a, b in zip(y, k3)))
        return tuple(
            a + dt / 6 * (b + 2 * c + 2 * d + e)
            for a, b, c, d, e in zip(y, k1, k2, k3, k4)
        )

    def energy(self, A, E, p1, p2):
        e = 0.5 * E @ E + 0.5 * np.sum((self.C @ A) ** 2)
        for p, k, q in ((p1, self.kappa, self.q), (p2, self.kappa2, self.q2)):
            e += k * np.sum(np.abs(p[self.od] - np.exp(1j * q * A) * p[self.ev]) ** 2)
        r1, r2 = np.abs(p1) ** 2, np.abs(p2) ** 2
        return (
            e
            + 0.5 * self.g * np.sum((r1 - self.n0) ** 2)
            + 0.5 * self.g2 * np.sum((r2 - self.n2) ** 2)
            + self.g12 * np.sum(r1 * r2)
        )
