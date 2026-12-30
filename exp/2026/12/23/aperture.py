"""Aperture angle: a point source at distance L from an absorbing screen with a hole of radius R, free pair field.

The transmitted field is locked in on a plane just behind the screen; its angular spectrum (2D FFT over the plane,
propagating part |k_perp| < k) gives theta50, the angle holding half the transmitted power. References: Kirchhoff (a
spherical wave cut by the disk on the screen plane, same grid and FFT) and the geometric cone, atan(R / L).
Fresnel number N_F = R^2 / (lambda L): diffraction (~ lambda / R) below 1, the aperture's own angle well above it.
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../21"))

from cpppair import CppPair  # noqa: E402


def theta50(U, dx, k):
    F = np.fft.fft2(U)
    ky = 2 * np.pi * np.fft.fftfreq(U.shape[0], dx)
    kz = 2 * np.pi * np.fft.fftfreq(U.shape[1], dx)
    kp = np.sqrt(ky[:, None] ** 2 + kz[None, :] ** 2)
    P = np.abs(F) ** 2
    m = kp < k
    o = np.argsort(kp[m])
    c = np.cumsum(P[m][o])
    k50 = kp[m][o][np.searchsorted(c, 0.5 * c[-1])]
    return np.degrees(np.arcsin(min(1.0, k50 / k)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--L", type=int, default=48)
    ap.add_argument("--Rs", default="0,6,9,14,20,28,40")
    ap.add_argument("--h", type=int, default=4, help="screen half-thickness")
    ap.add_argument(
        "--fmax",
        type=float,
        default=0.5,
        help="largest per-step damping (screen middle)",
    )
    ap.add_argument("--P", type=int, default=24)
    ap.add_argument(
        "--lam", type=float, default=8.294, help="lambda at this P (p2p.py)"
    )
    ap.add_argument("--amp", type=float, default=1e7)
    ap.add_argument("--ramp", type=float, default=2.0)
    ap.add_argument("--tend", type=int, default=300)
    ap.add_argument("--nwin", type=int, default=3)
    ap.add_argument("--nt", type=int, default=8)
    a = ap.parse_args()
    n = a.n
    k = 2 * np.pi / a.lam
    om = 2 * np.pi / a.P
    Xp = a.h + 4
    print(
        f"aperture: box {2 * n}^3, source x {-a.L}, screen |x| <= {a.h} (damping up to {a.fmax}/step), "
        f"plane x {Xp}, lambda {a.lam}",
        flush=True,
    )
    for R in [float(v) for v in a.Rs.split(",")]:
        t1 = time.time()
        Cp = CppPair(n, n, 1e18, 10**9, 0.0, n_threads=a.nt)
        N = Cp.N
        pos = np.array(Cp.al[0].leaf_pos, float)
        jA = int(np.argmin(((pos - np.array([-a.L, 0.0, 0.0])) ** 2).sum(axis=1)))
        if R > 0:
            rp = np.sqrt(pos[:, 1] ** 2 + pos[:, 2] ** 2)
            sel = (np.abs(pos[:, 0]) <= a.h) & (rp >= R)
            js = np.nonzero(sel)[0].astype(np.int32)
            f = 1 - a.fmax * np.sin(np.pi * (pos[js, 0] + a.h + 1) / (2 * a.h + 2)) ** 2
            Cp.al.pair_screen(0, np.ascontiguousarray(js), np.ascontiguousarray(f))
        z = lambda q: np.zeros((N, q), np.int64)  # noqa: E731
        Cp.al.set_pair_state(0, z(7), z(12), z(3), np.zeros(N, np.int64))
        pl = np.nonzero(pos[:, 0] == Xp)[0]
        Zp = np.zeros(len(pl), complex)
        t0 = a.tend - a.nwin * a.P
        for t in range(a.tend):
            ramp = min(1.0, t / (a.ramp * a.P))
            Cp.al.pair_add_p(
                0, jA, 5, 2 * int(round(a.amp * ramp * np.sin(om * t) / 2))
            )
            Cp.step(1)
            if t + 1 >= t0:
                Zp += Cp.arr("p")[pl, 5].astype(float) * np.exp(-1j * om * (t + 1))
        ys, zs = pos[pl, 1], pos[pl, 2]
        uy, uz = np.unique(ys), np.unique(zs)
        U = np.zeros((len(uy), len(uz)), complex)
        U[np.searchsorted(uy, ys), np.searchsorted(uz, zs)] = Zp
        dx = float(uy[1] - uy[0])
        th = theta50(U, dx, k)
        # Kirchhoff: spherical wave from A cut by the disk at x = 0, same grid
        Y, Zg = np.meshgrid(uy, uz, indexing="ij")
        r = np.sqrt(a.L**2 + Y**2 + Zg**2)
        K = np.exp(1j * k * r) / r
        if R > 0:
            K = K * (np.sqrt(Y**2 + Zg**2) < R)
        thK = theta50(K, dx, k)
        geo = np.degrees(np.arctan(R / a.L)) if R > 0 else float("nan")
        NF = R**2 / (a.lam * a.L)
        st = Cp.stats()
        print(
            f"  R {R:4.0f} N_F {NF:5.2f}: theta50 lattice {th:5.1f} deg, Kirchhoff {thK:5.1f}, geometric edge "
            f"{geo:5.1f} (half power of a uniform cone ~ {geo / np.sqrt(2):5.1f}), diffraction 1.6/(kR) "
            f"{np.degrees(1.6 / (k * R)) if R > 0 else float('nan'):5.1f}; plane power {np.sum(np.abs(U) ** 2):.3e}; "
            f"{time.time() - t1:.0f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
