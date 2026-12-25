import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import erf

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "14/jeans"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "07/receiver"))
from bloch import HEX, cells
from cube import geometry


def plaq_areas():
    out = []
    for a, b, c, d in cells():
        pts = [
            np.zeros(3),
            HEX[a] / 2,
            (HEX[a] - HEX[b]) / 2,
            (HEX[a] - HEX[b] + HEX[c]) / 2,
        ]
        out.append(0.5 * sum(np.cross(pts[i], pts[(i + 1) % 4]) for i in range(4)))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--R", type=float, default=8.0)
    ap.add_argument("--w", type=float, default=2.5)
    ap.add_argument("--tor", type=float, default=1.0)
    ap.add_argument("--pol", type=float, default=1.0)
    ap.add_argument("--dt", type=float, default=0.25)
    ap.add_argument("--t", type=float, default=40.0)
    ap.add_argument("--every", type=float, default=5.0)
    a = ap.parse_args()
    n, dt = a.n, a.dt
    t0 = time.time()
    C, bpos, ev, od, ppos = geometry(n)
    CT = C.T.tocsr()
    H = np.array(HEX, float)
    lb = np.tile(H / 2, (n**3, 1))
    Ap = np.repeat(plaq_areas(), n**3, axis=0)
    q = bpos - n / 2
    x, y, z = q[:, 0], q[:, 1], q[:, 2]
    rho = np.maximum(np.hypot(x, y), 1e-9)
    g = np.exp(-((rho - a.R) ** 2 + z**2) / a.w**2)
    Aphi = a.pol * rho * g
    G = (
        -a.tor
        * a.w
        * np.sqrt(np.pi)
        / 2
        * (erf((rho - a.R) / a.w) + erf(a.R / a.w))
        * np.exp(-(z**2) / a.w**2)
    )
    Avec = np.stack([-Aphi * y / rho, Aphi * x / rho, G], 1)
    A = (Avec * lb).sum(1)
    B = C @ A
    E = np.zeros_like(A)
    Bp = B.copy()
    site_b = np.repeat(np.arange(n**3), 8)
    nP = C.shape[0] // n**3
    site_p = np.tile(np.arange(n**3), nP)
    cen = np.stack(np.unravel_index(np.arange(n**3), (n, n, n)), 1) - n / 2 + 0.25

    def vec_b(f):
        return (
            np.stack(
                [
                    np.bincount(site_b, weights=f * lb[:, k], minlength=n**3)
                    for k in range(3)
                ],
                1,
            )
            / 2
        )

    def vec_p(f):
        return (
            np.stack(
                [
                    np.bincount(site_p, weights=f * Ap[:, k], minlength=n**3)
                    for k in range(3)
                ],
                1,
            )
            / 3
        )

    def diag(t):
        e = 0.5 * (E**2).sum() + 0.5 * (B * Bp).sum()
        hel = (vec_b(A) * vec_p(B)).sum()
        dens = np.bincount(
            site_b, weights=0.5 * E**2, minlength=n**3
        ) + np.bincount(site_p, weights=0.5 * B**2, minlength=n**3)
        r2 = (dens * (cen**2).sum(1)).sum() / dens.sum()
        ins = (np.abs(np.hypot(cen[:, 0], cen[:, 1]) - a.R) < 2 * a.w) & (
            np.abs(cen[:, 2]) < 2 * a.w
        )
        return e, hel, np.sqrt(r2), dens[ins].sum() / dens.sum()

    e0, h0, _, _ = diag(0)
    print(
        f"link3d: Kelvin lattice photon {n}^3 (E bonds, B plaquettes, linear vacuum, periodic), tube R {a.R} w {a.w}, toroidal {a.tor}, "
        f"poloidal {a.pol}, dt {dt}; E0 {e0:.4e}, magnetic helicity H0 {h0:+.4e} (H0/E0 {h0 / e0:+.3f}) | setup {time.time() - t0:.0f}s",
        flush=True,
    )
    steps = int(round(a.t / dt))
    ev_ = int(round(a.every / dt))
    for s in range(1, steps + 1):
        E += dt * (CT @ B)
        A -= dt * E
        Bp = B.copy()
        B -= dt * (C @ E)
        if s % ev_ == 0:
            e, h, rr, fin = diag(s * dt)
            print(
                f"  t {s * dt:6.1f}: energy/E0 {e / e0:.6f} | helicity/H0 {h / h0 if h0 else 0:+.4f} (H/E0 {h / e0:+.3f}) | rms r {rr:6.2f} | in tube {fin:.3f} | "
                f"curl check {np.abs(C @ A - B).max():.1e} | {time.time() - t0:.0f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
