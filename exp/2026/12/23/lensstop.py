"""Microscope on one run: a fixed GRIN lens (profile radius Rlens) behind an absorbing stop of radius Ra.

dx: image spot FWHM at the found focus, referred to the object by the magnification (focus distance / L).
dp: theta50 of the light entering the lens (angular spectrum on a plane between stop and lens).
Against sin eps_obj = Ra / sqrt(Ra^2 + L^2): Heisenberg dx = lambda / (2 sin eps), dp ~ (h / lambda) sin eps.
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../21"))

from aperture import theta50  # noqa: E402
from cpppair import CppPair  # noqa: E402
from lens import LV, fwhm  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--L", type=int, default=48)
    ap.add_argument("--T", type=int, default=24)
    ap.add_argument("--Rlens", type=float, default=32.0)
    ap.add_argument("--stops", default="8,12,16,24,32")
    ap.add_argument("--P", type=int, default=24)
    ap.add_argument("--lam", type=float, default=8.294)
    ap.add_argument("--Edn", type=int, default=256)
    ap.add_argument("--border", type=int, default=16)
    ap.add_argument("--amp", type=float, default=1e7)
    ap.add_argument("--tend", type=int, default=600)
    ap.add_argument("--nwin", type=int, default=4)
    ap.add_argument("--nt", type=int, default=8)
    a = ap.parse_args()
    n, L, T, lam = a.n, a.L, a.T, a.lam
    f = L / 2
    om = 2 * np.pi / a.P
    k = 2 * np.pi / lam
    n0 = 1 + a.Rlens**2 / (2 * f * T)
    xs0, xs1 = -T / 2 - 6, -T / 2 - 3  # stop slab
    xpl = -T / 2 - 2  # dp plane
    print(
        f"lensstop: box {2 * n}^3, A x {-L}, lens |x| <= {T / 2:g} n0 {n0:.3f} (Rlens {a.Rlens:g}), stop x "
        f"{xs0:g}..{xs1:g}, dp plane x {xpl:g}, lambda {lam}",
        flush=True,
    )
    rows = []
    for Ra in [float(v) for v in a.stops.split(",")]:
        t1 = time.time()
        Cp = CppPair(n, n, 1e18, 10**9, 0.0, n_threads=a.nt)
        N = Cp.N
        pos = np.array(Cp.al[0].leaf_pos, float)
        eps = np.full((N, 7), a.Edn, np.int64)
        for i in range(7):
            m = pos + LV[i] / 2
            r = np.sqrt(m[:, 1] ** 2 + m[:, 2] ** 2)
            inl = (np.abs(m[:, 0]) <= T / 2) & (r < a.Rlens)
            eps[inl, i] = np.rint(a.Edn * (n0 - r[inl] ** 2 / (2 * f * T)) ** 2).astype(
                np.int64
            )
        Cp.al.pair_eps(0, eps, a.Edn)
        rp = np.sqrt(pos[:, 1] ** 2 + pos[:, 2] ** 2)
        damp = np.ones(N)
        damp[(np.abs(pos[:, 0]) <= T / 2) & (rp >= a.Rlens)] = 0.5
        damp[(pos[:, 0] >= xs0) & (pos[:, 0] <= xs1) & (rp >= Ra)] = 0.5
        edge = n - a.border
        depth = np.maximum.reduce([np.abs(pos[:, c]) - edge for c in range(3)])
        b = depth > 0
        damp[b] = np.minimum(damp[b], 1 - 0.3 * (depth[b] / a.border) ** 2)
        js = np.nonzero(damp < 1)[0].astype(np.int32)
        Cp.al.pair_screen(0, js, np.ascontiguousarray(damp[js]))
        jA = int(np.argmin(((pos - np.array([-L, 0.0, 0.0])) ** 2).sum(axis=1)))
        z = lambda q: np.zeros((N, q), np.int64)  # noqa: E731
        Cp.al.set_pair_state(0, z(7), z(12), z(3), np.zeros(N, np.int64))
        reg = np.nonzero(
            ((pos[:, 0] > T / 2 + 2) & (pos[:, 0] < edge) & (rp < 40))
            | (pos[:, 0] == xpl)
        )[0]
        Z = np.zeros(len(reg), complex)
        t0 = a.tend - a.nwin * a.P
        for t in range(a.tend):
            ramp = min(1.0, t / (2 * a.P))
            Cp.al.pair_add_p(
                0, jA, 5, 2 * int(round(a.amp * ramp * np.sin(om * t) / 2))
            )
            Cp.step(1)
            if t + 1 >= t0:
                Z += Cp.arr("p")[reg, 5].astype(float) * np.exp(-1j * om * (t + 1))
        P = pos[reg]
        I = np.abs(Z) ** 2
        img = P[:, 0] > T / 2 + 2
        ax = img & (P[:, 1] == 0) & (P[:, 2] == 0)
        xf = P[ax, 0][int(np.argmax(I[ax]))]
        pl = P[:, 0] == xf
        wz = fwhm(P[pl & (P[:, 1] == 0), 2], I[pl & (P[:, 1] == 0)])
        wy = fwhm(P[pl & (P[:, 2] == 0), 1], I[pl & (P[:, 2] == 0)])
        Mg = xf / L
        # dp plane
        dp = P[:, 0] == xpl
        uy, uz = np.unique(P[dp, 1]), np.unique(P[dp, 2])
        U = np.zeros((len(uy), len(uz)), complex)
        U[np.searchsorted(uy, P[dp, 1]), np.searchsorted(uz, P[dp, 2])] = Z[dp]
        th = theta50(U, float(uy[1] - uy[0]), k)
        s_obj = Ra / np.hypot(Ra, L + xs1)
        dxo_z, dxo_y = wz / Mg, wy / Mg
        rows.append((Ra, s_obj, dxo_z, dxo_y, th))
        print(
            f"  stop {Ra:4.0f}: sin eps obj {s_obj:.3f}; focus x {xf:.0f} (M {Mg:.3f}); image FWHM z {wz:.2f} y {wy:.2f} "
            f"-> object dx z {dxo_z:.2f} y {dxo_y:.2f}; dx sin / lambda z {dxo_z * s_obj / lam:.3f} y "
            f"{dxo_y * s_obj / lam:.3f} (Heisenberg .5); theta50 in {th:.1f} deg, sin theta50 / sin eps "
            f"{np.sin(np.radians(th)) / s_obj:.3f}; dx sin(theta50) / lambda z {dxo_z * np.sin(np.radians(th)) / lam:.3f}; "
            f"{time.time() - t1:.0f}s",
            flush=True,
        )
    r = np.array(rows)
    if len(r) > 2:
        sz = np.polyfit(np.log(r[:, 1]), np.log(r[:, 2]), 1)[0]
        sy = np.polyfit(np.log(r[:, 1]), np.log(r[:, 3]), 1)[0]
        st = np.polyfit(np.log(r[:, 1]), np.log(np.sin(np.radians(r[:, 4]))), 1)[0]
        print(
            f"slopes vs sin eps: dx z {sz:.3f} y {sy:.3f} (Heisenberg -1); sin theta50 {st:.3f} (+1)"
        )


if __name__ == "__main__":
    main()
