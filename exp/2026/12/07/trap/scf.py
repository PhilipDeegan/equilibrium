import argparse
import time

import numpy as np
from scipy.sparse.linalg import cg

from big_antenna import HEX
from ops import lattice


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=56)
    ap.add_argument("--l", type=int, default=12)
    ap.add_argument("--lam", type=float, default=8)
    ap.add_argument("--w", type=float, default=4.0)
    ap.add_argument("--R", type=float, default=8)
    ap.add_argument("--m", type=float, default=0.95)
    ap.add_argument("--sat", type=float, default=5.0)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--T", type=float, default=60)
    ap.add_argument("--tend", type=float, default=150)
    ap.add_argument("--dt", type=float, default=0.1)
    a = ap.parse_args()
    t0 = time.time()
    n = a.n
    C, G, i = lattice(n)
    CT = C.T.tocsr()
    N = n**3
    H = np.array(HEX, float)
    c = n / 2
    pos = i.astype(float) - c + 0.25
    mid = np.repeat(pos, 8, axis=0) + np.tile(H / 4, (N, 1))
    hdir = np.tile(H / np.sqrt(3), (N, 1))
    rb = np.repeat(i.astype(float), 8, axis=0) + np.tile(H / 4, (N, 1))
    sponge = 8
    de = np.min(np.minimum(rb, n - rb), axis=1)
    ip = np.tile(i.astype(float), (24, 1))
    dp = np.min(np.minimum(ip, n - ip), axis=1)
    db = np.exp(-0.5 * np.clip((sponge - de) / sponge, 0, 1) ** 2 * a.dt)
    dpl = np.exp(-0.5 * np.clip((sponge - dp) / sponge, 0, 1) ** 2 * a.dt)
    f = np.fft.fftfreq(n) * 2 * np.pi
    KX, KY, KZ = np.meshgrid(f, f, f, indexing="ij")
    Kf = np.exp(-(KX**2 + KY**2 + KZ**2) * (a.R / 2) ** 2)
    GtG = (G.T @ G).tocsr()
    CtC = (CT @ C).tocsr()
    smooth = lambda x: np.fft.ifftn(np.fft.fftn(x.reshape(n, n, n)) * Kf).real.reshape(
        -1
    )
    rhobar = lambda E: smooth((E.reshape(N, 8) ** 2).sum(1))

    def factor(E, kap):
        r = rhobar(E)
        return np.repeat(1 - a.m * smooth(kap * r / (1 + kap * r)), 8)

    def divfree(E):
        x, _ = cg(GtG, G.T @ E, rtol=1e-10, maxiter=4000)
        return E - G @ x

    rad = a.l * a.lam / (2 * np.pi)
    rho = np.hypot(mid[:, 0], mid[:, 1])
    ph = np.arctan2(mid[:, 1], mid[:, 0])
    env = np.exp(-((rho - rad) ** 2 + mid[:, 2] ** 2) / (2 * a.w**2))
    E = divfree(env * np.cos(a.l * ph) * hdir[:, 2])
    S = divfree(env * np.sin(a.l * ph) * hdir[:, 2])
    nrm = np.abs(E).max()
    E, S = E / nrm, S / nrm
    w = np.sqrt((E @ (CtC @ E)) / (E @ E))
    psi, _ = cg(CtC, w * S, rtol=1e-8, maxiter=3000)
    B = C @ psi
    kap = a.sat / rhobar(E).max()
    U0 = 0.5 * (E @ E + B @ B)
    sp = np.hypot(np.hypot(pos[:, 0], pos[:, 1]) - rad, pos[:, 2])
    torus = sp <= 2.5 * a.w
    tp = np.tile(torus, 24)

    def ring_frac(E, B):
        return (
            0.5 * (E.reshape(N, 8) ** 2).sum(1)[torus].sum() + 0.5 * (B[tp] ** 2).sum()
        ) / (0.5 * (E @ E + B @ B))

    print(
        f"SCF by ringdown: l {a.l}, ring radius {rad:.1f}, w {a.w}, saturable well m {a.m}, k rhobar_peak = {a.sat}, "
        f"R {a.R}, box {n}^3, sponge {sponge}. Each iteration: freeze the well made by the current state, evolve the "
        f"LINEAR wave in it for T {a.T} (leaky parts leave into the sponge), rescale what remains, rebuild the well.",
        flush=True,
    )
    for it in range(a.iters):
        fac = factor(E, kap)
        U = 0.5 * (E @ E + B @ B)
        for st in range(int(a.T / a.dt)):
            B -= 0.5 * a.dt * (C @ (E * fac))
            E += a.dt * (CT @ B)
            B -= 0.5 * a.dt * (C @ (E * fac))
            E *= db
            B *= dpl
        U1 = 0.5 * (E @ E + B @ B)
        print(
            f"  iter {it}: in the frozen well, energy kept over T {a.T}: {U1 / U:.4f} (lifetime ~ "
            f"{-a.T / np.log(max(U1 / U, 1e-300)):.0f}); on ring {ring_frac(E, B):.3f}; min c^2 factor {fac.min():.2f}; "
            f"{time.time() - t0:.0f}s",
            flush=True,
        )
        s = np.sqrt(U0 / U1)
        E *= s
        B *= s
    print(
        "  free nonlinear evolution of the SCF state (well recomputed every step):",
        flush=True,
    )
    U = 0.5 * (E @ E + B @ B)
    for st in range(int(a.tend / a.dt) + 1):
        if st % int(25 / a.dt) == 0:
            print(
                f"    t {st * a.dt:5.0f}: energy kept {0.5 * (E @ E + B @ B) / U:.4f}, on ring {ring_frac(E, B):.3f}",
                flush=True,
            )
        fac = factor(E, kap)
        B -= 0.5 * a.dt * (C @ (E * fac))
        E += a.dt * (CT @ B)
        fac = factor(E, kap)
        B -= 0.5 * a.dt * (C @ (E * fac))
        E *= db
        B *= dpl
    e = 0.5 * (E.reshape(N, 8) ** 2).sum(1) + 0.5 * (B.reshape(24, N) ** 2).sum(0)
    rr = np.linalg.norm(pos, axis=1)
    rc = np.hypot(pos[:, 0], pos[:, 1])
    edges = [0, 4, 8, 12, 16, 20, 24, 28, 32, 40]
    print(
        "  final energy by distance from centre: "
        + " ".join(
            f"{lo}-{hi}:{e[(rr >= lo) & (rr < hi)].sum() / e.sum():.3f}"
            for lo, hi in zip(edges[:-1], edges[1:])
        ),
        flush=True,
    )
    print(
        f"  |z| < 4: {e[np.abs(pos[:, 2]) < 4].sum() / e.sum():.3f}; rms |z| {np.sqrt((e * pos[:, 2] ** 2).sum() / e.sum()):.1f}; "
        f"rms cylinder radius {np.sqrt((e * rc ** 2).sum() / e.sum()):.1f} (ring {rad:.1f})",
        flush=True,
    )
    np.savez_compressed(f"scf_state_l{a.l}_n{n}.npz", E=E, B=B)
    print(f"  done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
