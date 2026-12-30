import argparse
import time

import numpy as np

from equilibrium.substrate.walk import (
    CppWalk,
    cpp_sphere,
    healing_g,
    solid_angle,
    sponge_factor,
    to_complex,
    to_real,
)


def ring(c, normal_axis, r, M=384, tilt=(0.0, 0.0)):
    s = np.linspace(0, 2 * np.pi, M, endpoint=False)
    if normal_axis == "z":
        P = np.stack([r * np.cos(s), r * np.sin(s), 0 * s], 1)
    else:
        P = np.stack([r * np.cos(s), 0 * s, r * np.sin(s)], 1)
    ax, ay = tilt
    Rx = np.array(
        [[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]]
    )
    Ry = np.array(
        [[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]]
    )
    return P @ (Ry @ Rx).T + c


def winding(vals):
    d = np.angle(vals[1:] * np.conj(vals[:-1]))
    d = np.append(d, np.angle(vals[0] * np.conj(vals[-1])))
    return d.sum() / (2 * np.pi)


def fit_ring(P):
    c = P.mean(0)
    u, s, vt = np.linalg.svd(P - c)
    nrm = vt[2]
    e1, e2 = vt[0], vt[1]
    r = np.linalg.norm((P - c) - ((P - c) @ nrm)[:, None] * nrm, axis=1).mean()
    return c, e1, e2, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--R", type=float, default=36.0)
    ap.add_argument("--r0", type=float, default=10.0)
    ap.add_argument("--xi", type=float, default=3.0)
    ap.add_argument("--m", type=float, default=0.8)
    ap.add_argument("--T", type=int, default=6000)
    ap.add_argument("--every", type=int, default=1500)
    ap.add_argument("--modes", default="lockstep,coreless,link1,link2,unlinked")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--eps", type=float, default=0.03)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    alat = cpp_sphere(a.R, n_threads=a.threads)
    pos = np.array(alat[0].leaf_pos)
    g = healing_g(a.m, a.xi, 1.0, walk=True)
    f_sp, r_in = sponge_factor(pos)
    inner = np.linalg.norm(pos, axis=1) < r_in - 2
    from scipy.spatial import cKDTree

    tree = cKDTree(pos)
    print(
        f"tube survival: two-component walk (L, R each moving at c, mass term m {a.m} couples them), sphere R {a.R} ({len(pos)} cells), "
        f"xi {a.xi}, ring r0 {a.r0}; context: geometry jitter +-1 cell / +-5 deg, noise {a.eps}; {a.seeds} seeds; T {a.T} | "
        f"{time.time() - t0:.0f}s",
        flush=True,
    )
    for mode in a.modes.split(","):
        for seed in range(a.seeds):
            rng = np.random.default_rng(seed)
            jit = lambda: rng.uniform(-1, 1, 3)
            tl = tuple(np.radians(rng.uniform(-5, 5, 2)))
            PL = ring(jit(), "z", a.r0 + rng.uniform(-1, 1), tilt=tl)
            w = CppWalk(alat, 0, m=a.m, g=g, rho0=1.0, f=f_sp)
            v = w.v
            env = lambda P: (lambda d: d / np.sqrt(d**2 + a.xi**2))(
                cKDTree(P).query(pos)[0]
            )
            chiL = env(PL) * np.exp(0.5j * solid_angle(PL, pos, n_threads=a.threads))
            if mode == "lockstep":
                chiR = chiL.copy()
            elif mode == "coreless":
                chiR = np.ones(len(pos), complex)
            else:
                cR = (
                    np.array([a.r0, 0, 0]) + jit()
                    if mode != "unlinked"
                    else np.array([0, 0, 0]) + jit() + np.array([0, 0, 0])
                )
                rR = a.r0 + rng.uniform(-1, 1) if mode != "unlinked" else 5.0
                if mode == "unlinked":
                    cR = np.array([-a.r0 - 1.0, 0, 0]) + 0.3 * jit()
                PR = ring(cR, "y", rR, tilt=tuple(np.radians(rng.uniform(-5, 5, 2))))
                q = 2 if mode == "link2" else 1
                chiR = env(PR) * np.exp(
                    0.5j * q * solid_angle(PR, pos, n_threads=a.threads)
                )
            nz = lambda: a.eps * (
                rng.normal(size=len(pos)) + 1j * rng.normal(size=len(pos))
            )
            chiL = chiL + nz()
            chiR = chiR + nz()
            w.set_state(
                to_real(chiL[:, None] * v[None, :2]),
                to_real(chiR[:, None] * v[None, 2:]),
                t=0,
            )
            nL2, nR2 = np.vdot(v[:2], v[:2]).real, np.vdot(v[2:], v[2:]).real
            rows = []
            for t in range(0, a.T + 1, a.every):
                if t:
                    w.step(a.every)
                L, R = w.state()
                aL = to_complex(L) @ v[:2].conj() / nL2
                aR = to_complex(R) @ v[2:].conj() / nR2
                rho = w.density()
                coreL = inner & (np.abs(aL) ** 2 < 0.25)
                coreR = inner & (np.abs(aR) ** 2 < 0.25)
                lk = np.nan
                if coreL.sum() > 30:
                    c, e1, e2, r = fit_ring(pos[coreL])
                    s = np.linspace(0, 2 * np.pi, 360, endpoint=False)
                    path = c + r * (np.cos(s)[:, None] * e1 + np.sin(s)[:, None] * e2)
                    lk = winding(aR[tree.query(path)[1]])
                rows.append((t, rho[inner].min(), coreL.sum(), coreR.sum(), lk))
            print(
                f"  {mode:<9} seed {seed}: "
                + " | ".join(
                    f"t {t}: min total {mn:.3f}, L-core {cl}, R-core {cr}, R-winding along L ring {lk:+.2f}"
                    for t, mn, cl, cr, lk in rows[::2] + [rows[-1]]
                    if True
                )
                + f" | {time.time() - t0:.0f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
