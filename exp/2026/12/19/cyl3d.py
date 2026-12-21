import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "18" / "relax"))
from pinch3d import Net


class SoftNet(Net):
    soft = 0.0
    kmin = 0.0

    def sf(self, x):
        return x * (self.kmin + (1 - self.kmin) / (1 + self.soft * x**2))

    def sU(self, x):
        return 0.5 * self.kmin * x**2 + (1 - self.kmin) * np.log1p(
            self.soft * x**2
        ) / (2 * self.soft)

    def strain_energy(self, X):
        if self.soft == 0:
            return super().strain_energy(X)
        e = self.vol(X) / self.V0 - 1
        UV = self.kV * self.V0 * self.sU(e)
        q = self.length(X) / self.l0 - 1
        UL = self.kL * self.l0 * self.sU(q)
        return UV, UL, e

    def forces(self, X):
        if self.soft == 0:
            return super().forces(X)
        a, b, c = self.legs(X)
        bc, ca, ab = np.cross(b, c), np.cross(c, a), np.cross(a, b)
        e = np.einsum("ij,ij->i", a, bc) / 6 / self.V0 - 1
        g = self.kV * self.sf(e) / 6
        F = np.zeros_like(X)
        grads = (-(bc + ca + ab), bc, ca, ab)
        for j in range(4):
            for k in range(3):
                F[:, k] -= np.bincount(self.T[:, j], g * grads[j][:, k], self.n)
        dv = self.wrap(X[self.E[:, 1]] - X[self.E[:, 0]])
        l = np.linalg.norm(dv, axis=1)
        gl = self.kL * self.sf(l / self.l0 - 1)
        u = dv / l[:, None]
        for k in range(3):
            F[:, k] += np.bincount(self.E[:, 0], gl * u[:, k], self.n) - np.bincount(
                self.E[:, 1], gl * u[:, k], self.n
            )
        return F


def bcc_box(mx, my, mz):
    I, J, K = [
        a.ravel()
        for a in np.meshgrid(np.arange(mx), np.arange(my), np.arange(mz), indexing="ij")
    ]
    n = mx * my * mz
    corner = lambda i, j, k: ((i % mx) * my + (j % my)) * mz + (k % mz)
    centre = lambda i, j, k: n + corner(i, j, k)
    X = np.concatenate([np.stack([I, J, K], 1), np.stack([I, J, K], 1) + 0.5]).astype(
        float
    )
    T = []
    for ax in range(3):
        e = np.zeros(3, int)
        e[ax] = 1
        u = np.zeros(3, int)
        u[(ax + 1) % 3] = 1
        v = np.zeros(3, int)
        v[(ax + 2) % 3] = 1
        c0 = centre(I, J, K)
        c1 = centre(I + e[0], J + e[1], K + e[2])
        sq = [np.zeros(3, int), u, u + v, v]
        for q in range(4):
            a, b = e + sq[q], e + sq[(q + 1) % 4]
            T.append(
                np.stack(
                    [
                        c0,
                        c1,
                        corner(I + a[0], J + a[1], K + a[2]),
                        corner(I + b[0], J + b[1], K + b[2]),
                    ],
                    1,
                )
            )
    return X, np.array([mx, my, mz], float), np.concatenate(T)


def cylinder(mx, R):
    m = int(np.ceil(2 * R + 4))
    X, L, T = bcc_box(mx, m, m)
    c = m / 2
    rp = np.hypot(X[:, 1] - c, X[:, 2] - c)
    keep_t = (rp[T] <= R).all(1)
    T = T[keep_t]
    used = np.unique(T)
    remap = -np.ones(len(X), int)
    remap[used] = np.arange(len(used))
    X, T = X[used], remap[T]
    E = np.unique(
        np.sort(
            np.concatenate([T[:, [i, j]] for i in range(4) for j in range(i + 1, 4)]), 1
        ),
        axis=0,
    )
    return X, L, T, E, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lx", type=int, default=48)
    ap.add_argument("--R", type=float, default=10.0)
    ap.add_argument("--nw", type=int, default=4)
    ap.add_argument("--w", type=float, default=2.5)
    ap.add_argument("--amp", type=float, default=0.03)
    ap.add_argument("--twist", type=float, default=0.0)
    ap.add_argument("--wall", default="free", choices=["free", "fixed", "sponge"])
    ap.add_argument("--sw", type=float, default=3.0)
    ap.add_argument("--b", type=float, default=0.0)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--T", type=float, default=200.0)
    ap.add_argument("--every", type=int, default=100)
    ap.add_argument("--out", default="")
    ap.add_argument("--soft", type=float, default=0.0)
    ap.add_argument("--kmin", type=float, default=0.0)
    ap.add_argument("--init", default="")
    ap.add_argument("--rc", type=float, default=0.0)
    ap.add_argument("--kc", type=float, default=1.0)
    ap.add_argument("--edge", type=float, default=1.5)
    a = ap.parse_args()
    t0 = time.time()
    X, L, T, E, c = cylinder(a.lx, a.R)
    net = SoftNet(X, L, T, E, 1.0, 1.0, a.b, 0.0)
    net.soft = a.soft
    net.kmin = a.kmin
    n = len(X)
    if a.rc > 0:
        pcm = X[T[:, 0]] + sum(net.legs(X)) / 4
        rt = np.hypot(pcm[:, 1] - c, pcm[:, 2] - c)
        em = X[E[:, 0]] + 0.5 * net.wrap(X[E[:, 1]] - X[E[:, 0]])
        re_ = np.hypot(em[:, 1] - c, em[:, 2] - c)
        prof = lambda r: a.kc + (1 - a.kc) / (1 + np.exp(-(r - a.rc) / a.edge * 4))
        net.kV = prof(rt)
        net.kL = prof(re_)
    ev = net.wrap(X[E[:, 1]] - X[E[:, 0]])
    eh = ev / np.linalg.norm(ev, axis=1)[:, None]
    vol = net.V0.sum()
    rho = n / vol
    cl = np.sqrt((net.V0.sum() + (net.l0 * eh[:, 0] ** 4).sum()) / vol / rho)
    ct = np.sqrt(((net.l0 * eh[:, 0] ** 2 * eh[:, 1] ** 2).sum()) / vol / rho)
    lam = a.lx / a.nw
    k = 2 * np.pi / lam
    dy, dz = X[:, 1] - c, X[:, 2] - c
    rp = np.hypot(dy, dz)
    g = np.exp(-((rp / a.w) ** 2))
    ph = k * X[:, 0]
    U = np.zeros_like(X)
    Pv = np.zeros_like(X)
    U[:, 0] = a.amp / k * g * np.sin(ph)
    Pv[:, 0] = -cl * a.amp * g * np.cos(ph)
    if a.twist:
        eph = np.stack([np.zeros(n), -dz, dy], 1) / np.maximum(rp, 1e-9)[:, None]
        U += (a.twist * a.amp / k * g * rp / a.w * np.sin(ph))[:, None] * eph
        Pv += (-ct * a.twist * a.amp * g * rp / a.w * np.cos(ph))[:, None] * eph
    Y = X + U
    P = Pv.copy()
    if a.init:
        z = np.load(a.init)
        Y, P = z["Y"].copy(), z["P"].copy()
    wallpt = rp > a.R - 1.0
    damp = None
    if a.wall == "sponge":
        q = np.clip((rp - (a.R - a.sw)) / a.sw, 0, 1)
        damp = np.exp(-2.0 * a.dt * q**2)
    print(
        f"cyl3d: BCC cell net in a cylinder radius {a.R}, length {a.lx} periodic along the axis (ends joined), wall {a.wall}; {n} points, {len(T)} cells; "
        f"compression wave along the axis, {a.nw} wavelengths of {lam:.1f} cells in the length, core width {a.w}, strain amplitude {a.amp}, twist part {a.twist}; "
        f"stiffening b {a.b}; even softening s {a.soft} floor {a.kmin} (stiffness kmin + (1 - kmin) / (1 + s strain^2): loaded cells slower, compression and expansion alike); background core radius {a.rc} with stiffness x{a.kc} (speed x{np.sqrt(a.kc):.2f}), edge width {a.edge}; long-wave speeds: compression {cl:.3f}, shear {ct:.3f}",
        flush=True,
    )
    pc0 = X[T[:, 0]] + sum(net.legs(X)) / 4
    rpc = np.hypot(pc0[:, 1] - c, pc0[:, 2] - c)
    core_t = rpc < 1.5 * a.w

    def energy_pts(Y, P):
        UV, UL, es = net.strain_energy(Y)
        e = 0.5 * (P**2).sum(1)
        for j in range(4):
            e += np.bincount(T[:, j], UV / 4, n)
        for j in range(2):
            e += np.bincount(E[:, j], UL / 2, n)
        return e, es

    e0, es0 = energy_pts(Y, P)
    E0 = e0.sum()
    print(
        f"  start: core cell strain rms {np.sqrt((es0[core_t]**2).mean()):.4f}, max |strain| {np.abs(es0).max():.4f}; init {a.init or 'launched'}",
        flush=True,
    )
    prof0 = es0[core_t]
    xs0 = pc0[core_t, 0]
    bins = np.arange(0, a.lx + 1e-9, 0.5)

    def axial(es):
        h = np.histogram(xs0, bins, weights=es[core_t])[0] / np.maximum(
            np.histogram(xs0, bins)[0], 1
        )
        return h

    A0 = axial(es0)
    absorbed = 0.0
    F = net.forces(Y)
    steps = int(round(a.T / a.dt))
    print(
        f"  wave energy {E0:.4e}; {steps} steps dt {a.dt}; columns: t | share of energy in core (r < 1.5 w) / near wall (r > R - 1) | "
        f"axial profile: best overlap with the start profile (shifted) and the shift / (speed x t) | core amplitude / start | wall {a.wall} absorbed",
        flush=True,
    )
    for it in range(1, steps + 1):
        P += 0.5 * a.dt * F
        Y += a.dt * P
        F = net.forces(Y)
        P += 0.5 * a.dt * F
        if damp is not None:
            k0 = 0.5 * (P**2).sum()
            P *= damp[:, None]
            absorbed += k0 - 0.5 * (P**2).sum()
        if a.wall == "fixed":
            Y[wallpt] = X[wallpt]
            P[wallpt] = 0.0
        if it % a.every == 0 or it == steps:
            e, es = energy_pts(Y, P)
            tot = e.sum()
            A = axial(es)
            best, sh = -2, 0
            for s in range(len(A)):
                o = np.dot(np.roll(A0, s), A) / (
                    np.linalg.norm(A0) * np.linalg.norm(A) + 1e-30
                )
                if o > best:
                    best, sh = o, s
            t = it * a.dt
            exp_sh = (cl * t) % a.lx
            print(
                f"  t {t:7.1f} | {e[rp < 1.5 * a.w].sum() / tot:.3f} / {e[wallpt].sum() / tot:.4f} | overlap {best:.4f} at shift {sh * 0.5:5.1f} "
                f"(free travel {exp_sh:5.1f}) | core amp {np.abs(A).max() / np.abs(A0).max():.3f} | energy {(tot + absorbed) / E0 - 1:+.1e} absorbed {absorbed / E0:.3f} | {time.time() - t0:.0f}s",
                flush=True,
            )
    if a.out:
        np.savez(a.out, Y=Y, P=P, X=X, T=T, c=c)


if __name__ == "__main__":
    main()
