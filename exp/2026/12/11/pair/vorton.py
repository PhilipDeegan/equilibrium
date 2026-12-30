import argparse
import time

import numpy as np

from model2 import TwoPair


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--R", type=float, default=10)
    ap.add_argument("--Ns", type=int, nargs="+", default=[0, 4, 8])
    ap.add_argument("--q", type=float, default=0.2)
    ap.add_argument("--q2", type=float, default=0.0)
    ap.add_argument("--g2", type=float, default=0.1)
    ap.add_argument("--n2", type=float, default=1.5)
    ap.add_argument("--g12", type=float, default=0.25)
    ap.add_argument("--tend", type=float, default=60)
    ap.add_argument("--dt", type=float, default=0.02)
    ap.add_argument("--s", type=float, default=1.0)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--ex", type=float, default=1.0)
    ap.add_argument("--tilt", type=float, default=0.0)
    ap.add_argument("--off", type=float, default=0.0)
    ap.add_argument("--a2", type=float, default=1.0)
    a = ap.parse_args()
    S = a.s
    kappa, g, n0 = 1.0 * S, 0.1 / S, 1.0
    a.R, a.tend, a.dt = a.R * S, a.tend * S, a.dt / S
    a.q, a.q2 = a.q * S**-1.5, a.q2 * S**-1.5
    g2, g12, kappa2 = a.g2 / S, a.g12 / S, 1.0 * S
    xi = np.sqrt(kappa / (g * n0))
    print(
        f"refinement s {S}: lengths and times x s (R {a.R}, tend {a.tend}), kappa {kappa}, g {g:.4f}, g2 {g2:.4f}, "
        f"g12 {g12:.4f}, q {a.q:.4f}; report R/s and t/s",
        flush=True,
    )
    print(
        f"two-component loop: psi1 ring vortex (q {a.q}, xi {xi:.2f}, R {a.R}); psi2 (q2 {a.q2}, g2 {a.g2}, n2 {a.n2}, "
        f"g12 {a.g12}: bulk mu2 {a.g2 * a.n2 - a.g12 * n0:+.2f} -> suppressed outside the core) seeded in the core "
        f"winding N times along the loop; gauge field relaxed first with both fields frozen",
        flush=True,
    )
    for N in a.Ns:
        t0 = time.time()
        m = TwoPair(
            a.n,
            kappa=kappa,
            g=g,
            n0=n0,
            q=a.q,
            kappa2=kappa2,
            g2=g2,
            n2=a.n2,
            q2=a.q2,
            g12=g12,
        )
        if a.fast:
            from fast import accelerate2

            accelerate2(m)
        p = m.sites() - a.n / 2 + 0.25
        rho = np.hypot(p[:, 0], p[:, 1])
        ct, st = np.cos(np.radians(a.tilt)), np.sin(np.radians(a.tilt))
        q = p - np.array([a.off * S, 0, 0])
        q = np.stack(
            [q[:, 0] / a.ex, ct * q[:, 1] + st * q[:, 2], -st * q[:, 1] + ct * q[:, 2]],
            1,
        )
        rq = np.hypot(q[:, 0], q[:, 1])
        phi = np.arctan2(q[:, 1], q[:, 0])
        th = np.arctan2(q[:, 2], rq - a.R) - np.arctan2(q[:, 2], rq + a.R)
        d1 = np.hypot(rq - a.R, q[:, 2])
        p1 = np.sqrt(n0) * np.tanh(d1 / (np.sqrt(2) * xi)) * np.exp(1j * th)
        p2 = (
            a.a2
            * np.sqrt(a.n2)
            * np.exp(-(d1**2) / (2 * (0.7 * xi) ** 2))
            * np.exp(1j * N * phi)
        )
        A = np.zeros(8 * m.N)
        E = np.zeros(8 * m.N)
        if a.q or a.q2:
            for s_ in range(int(40 * S / a.dt)):
                _, dE, _, _ = m.rhs(A, E, p1, p2)
                E = (E + a.dt * dE) * (1 - 0.5 * a.dt)
                A = A + a.dt * E
        H0 = m.energy(A, E, p1, p2)
        rows = []
        for s in range(int(a.tend / a.dt) + 1):
            if s % int(10 * S / a.dt) == 0:
                r1, r2 = np.abs(p1) ** 2, np.abs(p2) ** 2
                core = r1 < 0.3 * n0
                rc = rho[core].mean() if core.any() else np.nan
                zc = p[core, 2].mean() if core.any() else np.nan
                in_core = r2[d1 < 2 * xi].sum() / max(r2.sum(), 1e-30) if True else 0
                wind = np.angle(np.sum(p2 * np.exp(-1j * phi))) if N == 0 else np.nan
                rows.append((s * a.dt / S, rc / S, zc / S))
                if core.sum() > 3:
                    dc = p[core] - p[core].mean(0)
                    ev = np.sort(np.linalg.eigvalsh(dc.T @ dc / core.sum()))[::-1]
                    ax = np.sqrt(2 * np.clip(ev[:2], 0, None)) / S
                    md = np.linalg.norm(dc, axis=1).mean() / S
                else:
                    ax, md = (np.nan, np.nan), np.nan
                print(
                    f"  N {N}: t/s {s * a.dt / S:5.1f}: core cells {core.sum():5d}, ring radius/s {rc / S:6.2f}, z/s {zc / S:+6.2f}; "
                    f"psi2 total {r2.sum():8.1f}, fraction near the seeded ring {r2[np.hypot(rho - rc, p[:, 2] - zc) < 2 * xi].sum() / max(r2.sum(), 1e-30):.2f}, "
                    f"Q per core cell {r2[np.hypot(rho - rc, p[:, 2] - zc) < 2 * xi].sum() / max(core.sum(), 1):.3f}; "
                    f"energy drift {(m.energy(A, E, p1, p2) - H0) / H0:+.1e}; centroid distance/s {md:5.2f}, axes/s {ax[0]:5.2f} {ax[1]:5.2f}; {time.time() - t0:.0f}s",
                    flush=True,
                )
            A, E, p1, p2 = m.step(A, E, p1, p2, a.dt)
        r = np.array(rows)
        print(
            f"  N {N}: radius {r[0, 1]:.2f} -> {r[-1, 1]:.2f}, travelled {r[-1, 2] - r[0, 2]:+.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
