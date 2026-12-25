import argparse
import time
from pathlib import Path

import numpy as np


def fwd(f, ax):
    return np.roll(f, -1, ax) - f


def bwd(f, ax):
    return np.roll(f, 1, ax) - f


def curl(A):
    ax, ay, az = A
    return (fwd(az, 1) - fwd(ay, 2), fwd(ax, 2) - fwd(az, 0), fwd(ay, 0) - fwd(ax, 1))


def curlT(B):
    bx, by, bz = B
    return (bwd(by, 2) - bwd(bz, 1), bwd(bz, 0) - bwd(bx, 2), bwd(bx, 1) - bwd(by, 0))


def tnode(v):
    s = 0.0
    for d in range(3):
        q = v[d] ** 2
        s = s + q + np.roll(q, 1, d)
    return 0.25 * s


def quad(f, a1, a2):
    g = f + np.roll(f, 1, a1)
    return g + np.roll(g, 1, a2)


def unode(B):
    return 0.125 * (
        quad(B[0] ** 2, 1, 2) + quad(B[1] ** 2, 0, 2) + quad(B[2] ** 2, 0, 1)
    )


def edge_sum(D):
    return tuple(D + np.roll(D, -1, d) for d in range(3))


def face_sum(D):
    out = []
    for a1, a2 in ((1, 2), (0, 2), (0, 1)):
        g = D + np.roll(D, -1, a1)
        out.append(g + np.roll(g, -1, a2))
    return tuple(out)


class Lattice:
    def __init__(self, g, dt):
        self.g = g
        self.dt = dt

    def force(self, A, D):
        B = curl(A)
        if self.g == 0:
            return curlT(B)
        S = face_sum(D)
        return curlT(tuple(B[d] * (1 + 0.5 * self.g * S[d]) for d in range(3)))

    def mom(self, v, D):
        if self.g == 0:
            return v
        S = edge_sum(D)
        return tuple(v[d] * (1 + self.g * S[d]) for d in range(3))

    def dfield(self, v, UA, A1):
        return tnode(v) - 0.5 * (UA + unode(curl(A1)))

    def init(self, A0, vm):
        self.A = A0
        self.v = vm
        Am = tuple(A0[d] - self.dt * vm[d] for d in range(3))
        self.D = tnode(vm) - 0.5 * (unode(curl(Am)) + unode(curl(A0)))
        self.p = self.mom(vm, self.D)
        self.iters = 0

    def step(self, tol=1e-13, kmax=40):
        dt = self.dt
        A = self.A
        G1 = self.force(A, self.D)
        if self.g == 0:
            self.v = tuple(self.p[d] - dt * G1[d] for d in range(3))
            self.p = self.v
            self.A = tuple(A[d] + dt * self.v[d] for d in range(3))
            return
        UA = unode(curl(A))
        v = self.v
        for k in range(kmax):
            A1 = tuple(A[d] + dt * v[d] for d in range(3))
            D = self.dfield(v, UA, A1)
            G2 = self.force(A, D)
            S = edge_sum(D)
            vn = tuple(
                (self.p[d] - 0.5 * dt * (G1[d] + G2[d])) / (1 + self.g * S[d])
                for d in range(3)
            )
            err = max(np.abs(vn[d] - v[d]).max() for d in range(3))
            v = vn
            if err < tol:
                break
        self.iters += k + 1
        A1 = tuple(A[d] + dt * v[d] for d in range(3))
        self.D = self.dfield(v, UA, A1)
        self.v = v
        self.p = self.mom(v, self.D)
        self.A = A1

    def lin_energy(self):
        B = curl(self.A)
        return 0.5 * sum((self.v[d] ** 2).sum() + (B[d] ** 2).sum() for d in range(3))

    def full_energy(self):
        L = (self.D + self.g * self.D**2).sum()
        return sum((self.p[d] * self.v[d]).sum() for d in range(3)) - L


def packet(m, lam, wid, c0, axis, pol, amp, dt):
    x = np.arange(m)
    off = [0.5 if d == pol else 0.0 for d in range(3)]
    X = np.meshgrid(*[x + off[d] for d in range(3)], indexing="ij")
    r2 = sum(((X[d] - c0[d] + m / 2) % m - m / 2) ** 2 for d in range(3))
    k0 = 2 * np.pi / lam
    f = np.exp(-r2 / (2 * wid**2)) * np.cos(k0 * X[axis])
    F = np.fft.fftn(f)
    kk = 2 * np.pi * np.fft.fftfreq(m)
    K = np.meshgrid(kk, kk, kk, indexing="ij")
    F = 2 * F * (K[axis] > 0)
    a = [np.zeros_like(F) for _ in range(3)]
    a[pol] = F
    Dd = [1 - np.exp(-1j * K[d]) for d in range(3)]
    den = sum(np.abs(Dd[d]) ** 2 for d in range(3))
    den[den == 0] = 1
    div = sum(Dd[d] * a[d] for d in range(3))
    a = [a[d] - np.conj(Dd[d]) * div / den for d in range(3)]
    s = dt * np.sqrt(sum(np.sin(K[d] / 2) ** 2 for d in range(3)))
    om = 2 * np.arcsin(np.minimum(s, 1.0)) / dt
    A0 = [np.real(np.fft.ifftn(a[d])) for d in range(3)]
    Am = [np.real(np.fft.ifftn(a[d] * np.exp(1j * om * dt))) for d in range(3)]
    vm = [(A0[d] - Am[d]) / dt for d in range(3)]
    sc = amp / max(np.abs(vm[d]).max() for d in range(3))
    return tuple(A0[d] * sc for d in range(3)), tuple(vm[d] * sc for d in range(3))


def run(A0, vm, g, dt, nsteps):
    L = Lattice(g, dt)
    L.init(A0, vm)
    e0 = (L.lin_energy(), L.full_energy())
    for n in range(nsteps):
        L.step()
    return L, e0


def diff_energy(Ls, ws):
    v = [sum(w * L.v[d] for L, w in zip(Ls, ws)) for d in range(3)]
    A = [sum(w * L.A[d] for L, w in zip(Ls, ws)) for d in range(3)]
    B = curl(A)
    return 0.5 * sum((v[d] ** 2).sum() + (B[d] ** 2).sum() for d in range(3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=48)
    ap.add_argument("--lam", type=float, default=6.0)
    ap.add_argument("--wid", type=float, default=0.6)
    ap.add_argument("--g", type=float, default=1.0)
    ap.add_argument("--dt", type=float, default=0.4)
    ap.add_argument("--amps", default="0.05,0.1,0.2")
    ap.add_argument("--pol", type=int, default=2)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    m = a.m
    wid = a.wid * a.lam
    d = m / 4
    ca = (m / 2 - d, m / 2, m / 2)
    cb = (m / 2, m / 2 - d, m / 2)
    nsteps = int(round(2 * d / a.dt))
    print(
        f"ehlat: bond/loop lattice m {m}, quadratic energy 1/2 sum v^2 + 1/2 sum (loop)^2, nonlinearity g (T - U)^2 per node, "
        f"g {a.g}; two packets lambda {a.lam}, envelope sigma {wid:.1f}, crossing at 90 deg, polarization axis {a.pol}, "
        f"dt {a.dt}, {nsteps} steps (travel {2 * d:.0f})",
        flush=True,
    )
    rows = []
    for amp in [float(s) for s in a.amps.split(",")]:
        t0 = time.time()
        A1, v1 = packet(m, a.lam, wid, ca, 0, a.pol, amp, a.dt)
        A2, v2 = packet(m, a.lam, wid, cb, 1, a.pol, amp, a.dt)
        Aab = tuple(A1[k] + A2[k] for k in range(3))
        vab = tuple(v1[k] + v2[k] for k in range(3))
        A11 = tuple(2 * A1[k] for k in range(3))
        v11 = tuple(2 * v1[k] for k in range(3))
        La, ea = run(A1, v1, a.g, a.dt, nsteps)
        Lb, eb = run(A2, v2, a.g, a.dt, nsteps)
        Lab, eab = run(Aab, vab, a.g, a.dt, nsteps)
        L2, e2 = run(A11, v11, a.g, a.dt, nsteps)
        cross = diff_energy([Lab, La, Lb], [1, -1, -1]) / eab[0]
        selfc = diff_energy([L2, La], [1, -2]) / e2[0]
        drift = (Lab.full_energy() - eab[1]) / eab[1]
        dmax = np.abs(Lab.D).max() * a.g
        rows.append((amp, cross, selfc))
        print(
            f"  peak bond rate {amp}: crossing-made share {cross:.3e}, lone-packet self-change share {selfc:.3e}, "
            f"ratio self/crossing {selfc / max(cross, 1e-300):.3g}; max g|T-U| {dmax:.2e}, full-energy drift {drift:.1e}, "
            f"mean iterations {Lab.iters / nsteps:.1f}; {time.time() - t0:.0f} s",
            flush=True,
        )
    if len(rows) > 1:
        lx = np.log([r[0] for r in rows])
        for j, name in ((1, "crossing"), (2, "self-change")):
            ly = np.log([max(r[j], 1e-300) for r in rows])
            print(
                f"  {name} share exponent vs amplitude: {np.polyfit(lx, ly, 1)[0]:+.2f}",
                flush=True,
            )
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        np.savez(a.out, rows=np.array(rows), m=m, lam=a.lam, g=a.g)


if __name__ == "__main__":
    main()
