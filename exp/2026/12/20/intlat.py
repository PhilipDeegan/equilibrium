import argparse
import time

import numpy as np
from ehlat import curl, curlT, packet


def rnd(y, den):
    return np.sign(y) * ((np.abs(y) + (den - 1) // 2) // den)


class IntLattice:
    def __init__(self, A0, Am, den):
        self.A = A0
        self.Am = Am
        self.den = den

    def step(self):
        C = curlT(curl(self.A))
        An = tuple(2 * self.A[d] - self.Am[d] - rnd(C[d], self.den) for d in range(3))
        self.Am = self.A
        self.A = An

    def back(self):
        C = curlT(curl(self.Am))
        Ap = tuple(2 * self.Am[d] - self.A[d] - rnd(C[d], self.den) for d in range(3))
        self.A, self.Am = self.Am, Ap


class CarryLattice(IntLattice):
    def __init__(self, A0, Am, den):
        super().__init__(A0, Am, den)
        self.r = tuple(np.zeros_like(x) for x in A0)

    def step(self):
        C = curlT(curl(self.A))
        S = tuple(C[d] + self.r[d] for d in range(3))
        f = tuple(S[d] // self.den for d in range(3))
        self.r = tuple(S[d] - self.den * f[d] for d in range(3))
        An = tuple(2 * self.A[d] - self.Am[d] - f[d] for d in range(3))
        self.Am = self.A
        self.A = An

    def back(self):
        C = curlT(curl(self.Am))
        base = tuple(C[d] - self.r[d] for d in range(3))
        f = tuple(-((-base[d]) // self.den) for d in range(3))
        rp = tuple(self.den * f[d] + self.r[d] - C[d] for d in range(3))
        Ap = tuple(2 * self.Am[d] - self.A[d] - f[d] for d in range(3))
        self.A, self.Am, self.r = self.Am, Ap, rp


class FloatLattice(IntLattice):
    def step(self):
        C = curlT(curl(self.A))
        An = tuple(2 * self.A[d] - self.Am[d] - C[d] / self.den for d in range(3))
        self.Am = self.A
        self.A = An


def energy(A, Am, dt):
    v = [(A[d] - Am[d]) / dt for d in range(3)]
    B = curl(A)
    return 0.5 * sum(
        (v[d].astype(float) ** 2).sum() + (B[d].astype(float) ** 2).sum()
        for d in range(3)
    )


def denergy(Ls, ws, dt):
    A = [sum(w * L.A[d] for L, w in zip(Ls, ws)) for d in range(3)]
    Am = [sum(w * L.Am[d] for L, w in zip(Ls, ws)) for d in range(3)]
    return energy(A, Am, dt)


def make(m, lam, wid, c0, axis, N, dt, integer):
    A0, vm = packet(m, lam, wid, c0, axis, 2, 1.0, dt)
    Am = [A0[d] - dt * vm[d] for d in range(3)]
    sc = N / max(np.abs(A0[d]).max() for d in range(3))
    if integer:
        return [np.rint(A0[d] * sc).astype(np.int64) for d in range(3)], [
            np.rint(Am[d] * sc).astype(np.int64) for d in range(3)
        ]
    return [A0[d] * sc for d in range(3)], [Am[d] * sc for d in range(3)]


KIND = IntLattice


def run(A0, Am, n, integer, den):
    L = (KIND if integer else FloatLattice)(
        tuple(x.copy() for x in A0), tuple(x.copy() for x in Am), den
    )
    for _ in range(n):
        L.step()
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=64)
    ap.add_argument("--lam", type=float, default=8.0)
    ap.add_argument("--wid", type=float, default=0.6)
    ap.add_argument("--den", type=int, default=4)
    ap.add_argument("--counts", default="3,10,30,100,1000,10000")
    ap.add_argument("--carry", type=int, default=0)
    a = ap.parse_args()
    m, den = a.m, a.den
    global KIND
    KIND = CarryLattice if a.carry else IntLattice
    dt = 1 / np.sqrt(den)
    wid = a.wid * a.lam
    d = m / 4
    ca = (m / 2 - d, m / 2, m / 2)
    cb = (m / 2, m / 2 - d, m / 2)
    n = int(round(2 * d / dt))
    print(
        f"intlat ({'remainder carried per bond' if a.carry else 'plain rounding'}): bond/loop lattice with integer counts, update A' = 2A - A_prev - round(L A / {den}) (sign-symmetric rounding, "
        f"exactly invertible; dt^2 = 1/{den}); m {m}, packets lambda {a.lam}, sigma {wid:.1f}, crossing at 90 deg, {n} steps",
        flush=True,
    )
    for N in [int(x) for x in a.counts.split(",")]:
        t0 = time.time()
        Aa, Ama = make(m, a.lam, wid, ca, 0, N, dt, True)
        Ab, Amb = make(m, a.lam, wid, cb, 1, N, dt, True)
        Aab = [Aa[k] + Ab[k] for k in range(3)]
        Amab = [Ama[k] + Amb[k] for k in range(3)]
        La = run(Aa, Ama, n, True, den)
        Lb = run(Ab, Amb, n, True, den)
        Lab = run(Aab, Amab, n, True, den)
        L2 = run([2 * x for x in Aa], [2 * x for x in Ama], n, True, den)
        e_ab = energy(Aab, Amab, dt)
        e_a = energy(Aa, Ama, dt)
        cross = denergy([Lab, La, Lb], [1, -1, -1], dt) / e_ab
        selfc = denergy([L2, La], [1, -2], dt) / (4 * e_a)
        Fa = run(
            [x.astype(float) for x in Aa], [x.astype(float) for x in Ama], n, False, den
        )
        dev = denergy([La, Fa], [1, -1], dt) / e_a
        drift = (energy(La.A, La.Am, dt) - e_a) / e_a
        R = KIND(La.A, La.Am, den)
        if a.carry:
            R.r = La.r
        for _ in range(n):
            R.back()
        exact = all(
            np.array_equal(R.A[k], Aa[k]) and np.array_equal(R.Am[k], Ama[k])
            for k in range(3)
        )
        nz = sum(int((x != 0).sum()) for x in Aa)
        print(
            f"  peak {N} counts ({nz} nonzero bonds): crossing-made share {cross:.3e}, lone-packet self-change {selfc:.3e}, "
            f"lone packet vs same start on the float lattice {dev:.3e}, energy drift {drift:+.2e}, stepped back to the exact "
            f"start: {exact}; {time.time() - t0:.0f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()
