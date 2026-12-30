import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "14/jeans"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "07/receiver"))
from bloch import HEX
from cube import geometry
from link3d import plaq_areas
from live3d import seed_A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--R", type=float, default=8.0)
    ap.add_argument("--w", type=float, default=2.5)
    ap.add_argument("--kind", default="linked")
    ap.add_argument("--Etot", type=float, default=1000.0)
    ap.add_argument("--dt", type=float, default=0.25)
    ap.add_argument("--t", type=float, default=200.0)
    ap.add_argument("--every", type=float, default=25.0)
    ap.add_argument("--wp2", type=float, default=1.0)
    ap.add_argument("--shape", default="ball")
    ap.add_argument("--wc", type=float, default=5.0)
    ap.add_argument("--kick", type=float, default=-1.0)
    ap.add_argument("--kamp", type=float, default=0.3)
    a = ap.parse_args()
    n, dt = a.n, a.dt
    t0 = time.time()
    C, bpos, ev, od, ppos = geometry(n)
    CT = C.T.tocsr()
    H = np.array(HEX, float)
    lb = np.tile(H / 2, (n**3, 1))
    Ap = np.repeat(plaq_areas(), n**3, axis=0)
    N3 = n**3
    site_b = np.repeat(np.arange(N3), 8)
    site_p = np.tile(np.arange(N3), C.shape[0] // N3)
    cen = np.stack(np.unravel_index(np.arange(N3), (n, n, n)), 1) - n / 2 + 0.25
    q = bpos - n / 2
    rho = np.hypot(q[:, 0], q[:, 1])
    if a.shape == "ball":
        prof = 1 / (1 + np.exp((np.linalg.norm(q, axis=1) - (a.R + a.wc)) / 1.0))
    else:
        prof = 1 / (1 + np.exp((np.hypot(rho - a.R, q[:, 2]) - a.wc) / 1.0))
    wp2 = a.wp2 * prof
    has = wp2 > 1e-6

    def eB(A):
        return 0.5 * ((C @ A) ** 2).sum()

    At = seed_A(bpos, lb, n, a.R, a.w, 1.0, 0.0)
    Apl = seed_A(bpos, lb, n, a.R, a.w, 0.0, 1.0)
    st, sp_ = np.sqrt(1 / eB(At)), np.sqrt(1 / eB(Apl))
    A = {
        "linked": np.sqrt(a.Etot / 2) * (st * At + sp_ * Apl),
        "mirror": np.sqrt(a.Etot / 2) * (st * At - sp_ * Apl),
        "tor": np.sqrt(a.Etot) * st * At,
        "pol": np.sqrt(a.Etot) * sp_ * Apl,
    }[a.kind]
    B = C @ A
    Bp = B.copy()
    D = np.zeros_like(A)
    J = np.zeros_like(A)
    rng = np.random.default_rng(1)
    region = np.linalg.norm(cen, axis=1) < a.R + a.wc + 2

    def vec_b(f):
        return (
            np.stack(
                [
                    np.bincount(site_b, weights=f * lb[:, k], minlength=N3)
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
                    np.bincount(site_p, weights=f * Ap[:, k], minlength=N3)
                    for k in range(3)
                ],
                1,
            )
            / 3
        )

    def report():
        eE = 0.5 * (D**2).sum()
        eM = 0.5 * (B * Bp).sum()
        eK = 0.5 * (J[has] ** 2 / wp2[has]).sum()
        dB = np.bincount(site_p, weights=0.5 * B**2, minlength=N3)
        dall = dB + np.bincount(site_b, weights=0.5 * D**2, minlength=N3)
        return (
            eE,
            eM,
            eK,
            dB[region].sum(),
            dall[region].sum() / dall.sum(),
            (vec_b(A) * vec_p(B)).sum(),
        )

    steps = int(round(a.t / dt))
    ev_ = int(round(a.every / dt))
    print(
        f"carrier3d: Kelvin lattice {n}^3 periodic, linear lossless; imposed carriers (cold, collisionless: dJ/dt = wp2 E, wp2 {a.wp2}, "
        f"{a.shape} wc {a.wc}, skin depth ~ {np.sqrt(1.5 / a.wp2):.2f}), J = 0 at start; seed {a.kind} tube R {a.R} w {a.w}, E {a.Etot}; "
        f"kick at t {a.kick} | setup {time.time() - t0:.0f}s",
        flush=True,
    )
    E00 = None
    for s in range(1, steps + 1):
        Eb = D
        J += dt * wp2 * Eb
        D += dt * (CT @ B - J)
        A -= dt * D
        Bp = B.copy()
        B -= dt * (C @ D)
        if a.kick > 0 and abs(s * dt - a.kick) < dt / 2:
            D += (
                a.kamp
                * np.sqrt(2 * a.Etot / D.size)
                * rng.standard_normal(D.size)
                * has
            )
        if s == 1:
            eE, eM, eK, _, _, h0 = report()
            E00 = eE + eM + eK
        if s % ev_ == 0:
            eE, eM, eK, mreg, fin, hel = report()
            tot = eE + eM + eK
            print(
                f"  t {s * dt:7.1f}: magnetic {eM / E00:.4f} (in region {mreg / E00:.4f}) electric {eE / E00:.4f} carrier {eK / E00:.4f} | "
                f"region share {fin:.4f} | helicity/E0 {hel / E00:+.4f} | total/E0 {tot / E00:.6f} | {time.time() - t0:.0f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
