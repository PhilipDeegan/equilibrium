import argparse
import time

import numpy as np
from pinch3d import Net, bcc_mesh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=48)
    ap.add_argument("--v", type=float, default=1.5)
    ap.add_argument("--s", type=float, default=1.0)
    ap.add_argument("--swirl", type=float, default=0.0)
    ap.add_argument("--wid", type=float, default=1.5)
    ap.add_argument("--dt", type=float, default=0.03)
    ap.add_argument("--dist", type=float, default=30.0)
    ap.add_argument("--x0", type=float, default=9.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--rc", type=float, default=0.0)
    ap.add_argument("--kc", type=float, default=1.0)
    ap.add_argument("--b", type=float, default=0.0)
    ap.add_argument("--a", type=float, default=0.0)
    ap.add_argument("--match", type=int, default=0)
    ap.add_argument("--push", type=float, default=1.0)
    ap.add_argument("--flux", type=float, default=0.0)
    ap.add_argument("--ramp", type=float, default=0.0)
    ap.add_argument("--sponge", type=float, default=0.0)
    a = ap.parse_args()
    t0 = time.time()
    X, L, T, E = bcc_mesh(a.m)
    c = L / 2
    net = Net(X, L, T, E, 1.0, 1.0, a.b, 0.0)
    if a.match:
        net.am = a.a
    if a.rc > 0:
        pc = X[net.T[:, 0]] + sum(net.legs(X)) / 4
        tin = np.hypot(pc[:, 1] - c, pc[:, 2] - c) < a.rc
        em = X[E[:, 0]] + 0.5 * net.wrap(X[E[:, 1]] - X[E[:, 0]])
        ein = np.hypot(em[:, 1] - c, em[:, 2] - c) < a.rc
        net.kV = np.where(tin, a.kc, 1.0)
        net.kL = np.where(ein, a.kc, 1.0)
    axis = (np.abs(X[:, 1] - c) < 1e-9) & (np.abs(X[:, 2] - c) < 1e-9)
    ax_i = np.where(axis)[0][np.argsort(X[axis, 0])]
    Y, V = X.copy(), np.zeros_like(X)
    T_end = a.dist / a.v if a.v > 0 else 20.0
    steps = int(round(T_end / a.dt))

    def drive(t):
        xc = a.x0 + a.v * t
        d = net.wrap(Y - np.array([xc, c, c]))
        r2 = (d**2).sum(1)
        g = np.exp(-r2 / a.wid**2)
        near = g > 1e-6
        F = np.zeros_like(Y)
        F[near] = -a.push * a.s * d[near] / a.wid * g[near, None]
        if a.swirl != 0:
            sw = np.stack([np.zeros(near.sum()), -d[near, 2], d[near, 1]], 1)
            F[near] += a.swirl * a.s * sw / a.wid * g[near, None]
        return F * (min(1.0, t / a.ramp) if a.ramp > 0 else 1.0)

    rps = np.hypot(X[:, 1] - c, X[:, 2] - c)
    damp = None
    if a.sponge > 0:
        q = np.clip((rps - (L / 2 - a.sponge)) / a.sponge, 0, 1)
        damp = np.exp(-2.0 * a.dt * q**2)
    absorbed = 0.0

    print(
        f"mover3d: BCC cell net m {a.m}, compact driven disturbance (inward push strength {a.s} x push {a.push}, carried flux content with pinch coupling kappa {a.flux} (energy kappa n^2 V/V0: content pulls its cells in), swirl {a.swirl:+.0f} about the path, width {a.wid}) "
        f"moving along x at speed {a.v} for {a.dist} cube spacings; column radius {a.rc} with cell stiffness x{a.kc} inside (speeds inside x{np.sqrt(a.kc):.2f}), stiffening b {a.b}, size->inertia link a {a.a} (cell inertia 1 + a x mean volume change of its cells: bigger cells cost more time); matched {bool(a.match)} (volume stiffness / (1 + a e): impedance kept, only speed changes) (net speeds measured earlier: across ~1.2, along ~1.8)",
        flush=True,
    )
    pc0 = X[net.T[:, 0]] + sum(net.legs(X)) / 4

    def content(t):
        if a.flux <= 0:
            return None
        xc_ = a.x0 + a.v * t
        dd_ = net.wrap(pc0 - np.array([xc_, c, c]))
        return np.exp(-(dd_**2).sum(1) / a.wid**2)

    def flux_force(Yq, n):
        if n is None:
            return 0.0, 0.0
        av, bv, cv = net.legs(Yq)
        bc, ca, ab = np.cross(bv, cv), np.cross(cv, av), np.cross(av, bv)
        vol = np.einsum("ij,ij->i", av, bc) / 6
        g = a.flux * n**2 / net.V0 / 6
        Ff = np.zeros_like(Yq)
        grads = (-(bc + ca + ab), bc, ca, ab)
        for j in range(4):
            for k in range(3):
                Ff[:, k] -= np.bincount(net.T[:, j], g * grads[j][:, k], len(X))
        return Ff, (a.flux * n**2 * vol / net.V0).sum()

    nv = np.zeros(len(X))
    for j in range(4):
        nv += np.bincount(net.T[:, j], minlength=len(X))

    def mass_and_extra(Yq, Pq):
        legs = net.legs(Yq)
        av, bv, cv = legs
        bc, ca, ab = np.cross(bv, cv), np.cross(cv, av), np.cross(av, bv)
        vol = np.einsum("ij,ij->i", av, bc) / 6
        e = vol / net.V0 - 1
        eb = np.zeros(len(X))
        for j in range(4):
            eb += np.bincount(net.T[:, j], e, len(X))
        eb /= nv
        M = np.maximum(1 + a.a * eb, 0.2)
        if a.a == 0:
            return M, 0.0
        wv = (Pq**2).sum(1) / (2 * M**2 * nv)
        ct = a.a / net.V0 * sum(wv[net.T[:, j]] for j in range(4)) / 6
        Fx = np.zeros_like(Yq)
        grads = (-(bc + ca + ab), bc, ca, ab)
        for j in range(4):
            for k in range(3):
                Fx[:, k] += np.bincount(net.T[:, j], ct * grads[j][:, k], len(X))
        return M, Fx

    Pm = np.zeros_like(X)
    M, Fx = mass_and_extra(Y, Pm)
    ncur = content(0.0)
    Ffl, Uf = flux_force(Y, ncur)
    F = net.forces(Y) + drive(0.0) + Fx + Ffl
    work = Uf
    U0f = Uf
    E_ini = None
    for it in range(1, steps + 1):
        Pm += 0.5 * a.dt * F
        M, _ = mass_and_extra(Y, Pm)
        Y += a.dt * Pm / M[:, None]
        Fd = drive(it * a.dt)
        M, Fx = mass_and_extra(Y, Pm)
        if ncur is not None:
            nnew = content(it * a.dt)
            _, Ua = flux_force(Y, ncur)
            Ffl, Ub = flux_force(Y, nnew)
            work += Ub - Ua
            ncur = nnew
        else:
            Ffl = 0.0
        F = net.forces(Y) + Fd + Fx + Ffl
        Pm += 0.5 * a.dt * F
        if damp is not None:
            ke0 = ((Pm**2).sum(1) / (2 * M)).sum()
            Pm *= damp[:, None]
            absorbed += ke0 - ((Pm**2).sum(1) / (2 * M)).sum()
        V = Pm / M[:, None]
        work += a.dt * (Fd * V).sum()
        if it == 30:
            print(
                f"  {(time.time() - t0) / 30 * steps / 60:.1f} min estimated",
                flush=True,
            )
    xc = a.x0 + a.v * T_end
    u = net.wrap(Y - X)
    dy, dz = X[:, 1] - c, X[:, 2] - c
    rp = np.hypot(dy, dz)
    ring = (rp > 0.9) & (rp < 2.6)
    phi = np.arctan2(dz, dy)
    ur = (u[:, 1] * dy + u[:, 2] * dz) / np.maximum(rp, 1e-9)
    uphi = (-u[:, 1] * dz + u[:, 2] * dy) / np.maximum(rp, 1e-9)
    beh = (xc - X[:, 0]) % L
    bins = np.arange(2.0, a.dist - 1, 1.0)
    rows = []
    for b0 in bins:
        sel = ring & (beh >= b0) & (beh < b0 + 1)
        if sel.sum() == 0:
            continue
        rows.append(
            (
                b0 + 0.5,
                ur[sel].mean(),
                uphi[sel].mean(),
                (ur[sel] * np.exp(-1j * phi[sel])).mean(),
            )
        )
    R = np.array(rows, dtype=complex)
    d_, urm, upm, h1 = R[:, 0].real, R[:, 1].real, R[:, 2].real, R[:, 3]

    def spacing(sig):
        sig = sig - sig.mean()
        n = len(sig)
        P = np.abs(np.fft.rfft(sig * np.hanning(n), 8 * n)) ** 2
        k = np.fft.rfftfreq(8 * n, 1.0)
        P[0] = 0
        ip = np.argmax(P)
        return 1 / k[ip] if k[ip] > 0 else np.inf

    zr = len(np.where(np.diff(np.sign(urm)) != 0)[0])
    zp = len(np.where(np.diff(np.sign(upm)) != 0)[0])
    ph = np.unwrap(np.angle(h1))

    def zsp(sig):
        z = np.where(np.diff(np.sign(sig)) != 0)[0]
        return 2 * np.mean(np.diff(d_[z])) if len(z) > 1 else np.nan

    print(
        f"  zero-crossing spacing (full cycle): squeeze {zsp(urm):.2f}, twist {zsp(upm):.2f}; squeeze sign pattern "
        + "".join("+" if x > 0 else "-" for x in urm),
        flush=True,
    )
    UV, UL, es = net.strain_energy(Y)
    print(
        f"  cell volume change extremes: min {es.min():+.4f}, max {es.max():+.4f}; cells below -0.8: {(es < -0.8).sum()}, below -0.95: {(es < -0.95).sum()}, inverted: {(es <= -1).sum()} of {len(es)}",
        flush=True,
    )
    pcY = Y[net.T[:, 0]] + sum(net.legs(Y)) / 4
    dd = net.wrap(pcY - np.array([xc, c, c]))
    rr_ = np.linalg.norm(dd, axis=1)
    rperp = np.hypot(dd[:, 1], dd[:, 2])
    behind_t = (
        ((-dd[:, 0]) > 2.5) & ((-dd[:, 0]) < max(a.v * T_end - 1, 3)) & (rperp < 2.6)
    )
    print(
        f"  cell volume change: at the swirl (r<2) {es[rr_ < 2].mean():+.4e}, shell r 2-4 {es[(rr_ >= 2) & (rr_ < 4)].mean():+.4e}, "
        f"along the trail (r_perp<2.6) {es[behind_t].mean() if behind_t.any() else float('nan'):+.4e}",
        flush=True,
    )
    Mf, _ = mass_and_extra(Y, Pm)
    dv_ = net.wrap(Y - np.array([xc, c, c]))
    rv_ = np.linalg.norm(dv_, axis=1)
    rpv = np.hypot(dv_[:, 1], dv_[:, 2])
    trv = (-dv_[:, 0] > 2.5) & (-dv_[:, 0] < max(a.v * T_end - 1, 3)) & (rpv < 2.6)
    print(
        f"  time cost (cell inertia - 1): total {(Mf - 1).sum():+.4e} over {len(Mf)} points (mean {(Mf - 1).mean():+.2e}); at the swirl r<2 {(Mf[rv_ < 2] - 1).sum():+.3e}, "
        f"trail {(Mf[trv] - 1).sum():+.3e}, rest {(Mf[(rv_ >= 2) & ~trv] - 1).sum():+.3e}; volume change total {es.sum():+.3e} (fixed box: ~0)",
        flush=True,
    )
    Etot = (
        UV.sum()
        + UL.sum()
        + ((Pm**2).sum(1) / (2 * Mf)).sum()
        + (flux_force(Y, ncur)[1] if ncur is not None else 0.0)
    )
    print(
        f"  energy in net {Etot:.4e} + absorbed by sponge {absorbed:.4e} vs drive work {work:.4e} (ratio-1 {(Etot + absorbed) / work - 1:+.1e}); ramp {a.ramp}, sponge width {a.sponge}",
        flush=True,
    )
    print(
        f"  done: work by the drive {work:.3e}; trail behind the mover, ring r 0.9-2.6 around the path, 1-spacing bins over {d_[-1] - d_[0]:.0f}: "
        f"squeeze (radial) rms {urm.std():.3e}, spacing {spacing(urm):.2f}, sign changes {zr}; twist (azimuthal) rms {upm.std():.3e} mean {upm.mean():+.3e}, "
        f"spacing {spacing(upm):.2f}, sign changes {zp}; one-sided (helix) part |m1| mean {np.abs(h1).mean():.3e} vs squeeze {np.abs(urm).mean():.3e}, "
        f"its turning over the trail {(ph[-1] - ph[0]) / (2 * np.pi):+.2f} turns | {time.time() - t0:.0f}s",
        flush=True,
    )
    for q in range(0, len(d_), max(1, len(d_) // 12)):
        print(
            f"    {d_[q]:5.1f} behind: squeeze {urm[q]:+.3e}  twist {upm[q]:+.3e}  helix part {abs(h1[q]):.2e}",
            flush=True,
        )
    if a.out:
        np.savez(
            a.out,
            Y=Y,
            V=V,
            X=X,
            es=es,
            Mf=Mf,
            T=net.T,
            L=net.L,
            xc=xc,
            c=c,
            vel=a.v,
            kappa=a.flux,
            swirl=a.swirl,
        )


if __name__ == "__main__":
    main()
