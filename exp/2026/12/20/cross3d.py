import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "18" / "relax"))
from pinch3d import Net, bcc_mesh


class RuleNet(Net):
    g = 0.0

    def strain_energy(self, X):
        e = self.vol(X) / self.V0 - 1
        q = self.length(X) / self.l0 - 1
        f = lambda x: 0.5 * x**2 + self.g * x**3 / 3 + 0.25 * self.b * x**4
        return self.kV * self.V0 * f(e), self.kL * self.l0 * f(q), e

    def forces(self, X):
        a, b, c = self.legs(X)
        bc, ca, ab = np.cross(b, c), np.cross(c, a), np.cross(a, b)
        e = np.einsum("ij,ij->i", a, bc) / 6 / self.V0 - 1
        df = lambda x: x + self.g * x**2 + self.b * x**3
        gv = self.kV * df(e) / 6
        F = np.zeros_like(X)
        grads = (-(bc + ca + ab), bc, ca, ab)
        for j in range(4):
            for k in range(3):
                F[:, k] -= np.bincount(self.T[:, j], gv * grads[j][:, k], self.n)
        dv = self.wrap(X[self.E[:, 1]] - X[self.E[:, 0]])
        l = np.linalg.norm(dv, axis=1)
        gl = self.kL * df(l / self.l0 - 1)
        u = dv / l[:, None]
        for k in range(3):
            F[:, k] += np.bincount(self.E[:, 0], gl * u[:, k], self.n) - np.bincount(
                self.E[:, 1], gl * u[:, k], self.n
            )
        return F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=32)
    ap.add_argument("--rule", default="linear", choices=["linear", "even", "odd"])
    ap.add_argument("--coef", type=float, default=0.0)
    ap.add_argument("--amps", default="0.01,0.02,0.04")
    ap.add_argument("--angle", type=float, default=90.0)
    ap.add_argument("--lam", type=float, default=6.0)
    ap.add_argument("--w", type=float, default=3.0)
    ap.add_argument("--start", type=float, default=9.0)
    ap.add_argument("--dt", type=float, default=0.05)
    a = ap.parse_args()
    t0 = time.time()
    X, L, T, E = bcc_mesh(a.m)
    net = RuleNet(X, L, T, E, 1.0, 1.0, a.coef if a.rule == "even" else 0.0, 0.0)
    net.g = a.coef if a.rule == "odd" else 0.0
    ev = net.wrap(X[E[:, 1]] - X[E[:, 0]])
    eh = ev / np.linalg.norm(ev, axis=1)[:, None]
    vol = L**3
    rho = len(X) / vol
    c0 = L / 2
    ctr = np.array([c0, c0, c0])
    th = np.radians(a.angle)
    dirs = [np.array([1.0, 0, 0]), np.array([np.cos(th), np.sin(th), 0.0])]
    speed = [
        np.sqrt((net.V0.sum() + (net.l0 * (eh @ n) ** 4).sum()) / vol / rho)
        for n in dirs
    ]
    k = 2 * np.pi / a.lam
    T_end = 2 * a.start / min(speed)
    steps = int(round(T_end / a.dt))
    print(
        f"cross3d: BCC net m {a.m}, rule {a.rule} coef {a.coef} (cell energy 1/2 e^2 + g e^3/3 [odd] + b e^4/4 [even]); two compression packets "
        f"(wavelength {a.lam}, width {a.w}) crossing at {a.angle} deg at the centre, starting {a.start} out; speeds {speed[0]:.3f}, {speed[1]:.3f}; "
        f"{steps} steps; scattered = run(A+B) - run(A) - run(B), measured after the crossing",
        flush=True,
    )

    def packet(i, amp):
        n = dirs[i]
        p0 = ctr - a.start * n
        d = net.wrap(X - p0)
        s = d @ n
        perp = d - s[:, None] * n
        env = np.exp(-(s**2 + (perp**2).sum(1)) / a.w**2)
        u = amp / k * env * np.sin(k * s)
        du = amp * env * np.cos(k * s)
        return u[:, None] * n, (-speed[i] * du)[:, None] * n

    def run(parts):
        Y = X.copy()
        P = np.zeros_like(X)
        for U, V in parts:
            Y += U
            P += V
        F = net.forces(Y)
        for _ in range(steps):
            P += 0.5 * a.dt * F
            Y += a.dt * P
            F = net.forces(Y)
            P += 0.5 * a.dt * F
        return net.wrap(Y - X), P

    lin = Net(X, L, T, E, 1.0, 1.0, 0.0, 0.0)

    def lin_energy(U, P):
        UV, UL, _ = lin.strain_energy(X + U)
        return 0.5 * (P**2).sum() + UV.sum() + UL.sum()

    rows = []
    for amp in [float(x) for x in a.amps.split(",")]:
        pa, pb = packet(0, amp), packet(1, amp)
        Ua, Pa = run([pa])
        Ub, Pb = run([pb])
        Uab, Pab = run([pa, pb])
        Ua2, Pa2 = run([(2 * pa[0], 2 * pa[1])])
        Ein = lin_energy(pa[0], pa[1]) + lin_energy(pb[0], pb[1])
        Esc = lin_energy(Uab - Ua - Ub, Pab - Pa - Pb)
        Eself = lin_energy(Ua2 - 2 * Ua, Pa2 - 2 * Pa)
        Ea = lin_energy(pa[0], pa[1])
        rows.append((amp, Esc / Ein, Eself / (4 * Ea)))
        print(
            f"  strain amplitude {amp}: crossing-made share {Esc / Ein:.3e} | single-packet self-change share (2A vs 2 x A) {Eself / (4 * Ea):.3e} | {time.time() - t0:.0f}s",
            flush=True,
        )
    r = np.array(rows)
    if len(r) > 1 and (r[:, 1] > 0).all() and (r[:, 2] > 0).all():
        s1 = np.polyfit(np.log(r[:, 0]), np.log(r[:, 1]), 1)[0]
        s2 = np.polyfit(np.log(r[:, 0]), np.log(r[:, 2]), 1)[0]
        print(
            f"  share vs amplitude exponent: crossing {s1:+.2f}, single self-change {s2:+.2f} (odd 3-wave: share ~ A^2; even 4-wave: ~ A^4; "
            f"linear: round-off)",
            flush=True,
        )


if __name__ == "__main__":
    main()
