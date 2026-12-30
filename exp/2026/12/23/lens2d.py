"""Microscope in 2D (thin z): z-link point source, slit stop of half-width Ra, cylindrical GRIN lens; high N_F.

dx: image spot FWHM along y at the found focus, referred to the object by M = (focus distance) / (object distance).
dp: theta50 of the light entering the lens (1D angular spectrum along y between stop and lens).
Slit (sinc^2): FWHM .443 lambda / sin eps; Heisenberg lambda / (2 sin eps).
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../21"))

from cpppair import CppPair  # noqa: E402
from lens import LV, fwhm  # noqa: E402


def theta50_1d(u, dx, k):
    F = np.fft.fft(u)
    ky = np.abs(2 * np.pi * np.fft.fftfreq(len(u), dx))
    P = np.abs(F) ** 2
    m = ky < k
    o = np.argsort(ky[m])
    c = np.cumsum(P[m][o])
    k50 = ky[m][o][np.searchsorted(c, 0.5 * c[-1])]
    return np.degrees(np.arcsin(min(1.0, k50 / k)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int, default=240)
    ap.add_argument("--ny", type=int, default=160)
    ap.add_argument("--L", type=int, default=200)
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--Rlens", type=float, default=100.0)
    ap.add_argument("--stops", default="25,40,60,80,100")
    ap.add_argument("--P", type=int, default=24)
    ap.add_argument("--lam", type=float, default=8.294)
    ap.add_argument("--Edn", type=int, default=256)
    ap.add_argument("--border", type=int, default=24)
    ap.add_argument("--amp", type=float, default=1e7)
    ap.add_argument("--tend", type=int, default=1500)
    ap.add_argument("--nwin", type=int, default=4)
    ap.add_argument("--nt", type=int, default=8)
    a = ap.parse_args()
    L, T, lam = a.L, a.T, a.lam
    f = L / 2
    om = 2 * np.pi / a.P
    k = 2 * np.pi / lam
    n0 = 1 + a.Rlens**2 / (2 * f * T)
    xs0, xs1 = -T / 2 - 8, -T / 2 - 4
    xpl = -T / 2 - 2
    print(
        f"lens2d: box {2 * a.nx} x {2 * a.ny} x 4, A x {-L}, lens |x| <= {T / 2:g} n0 {n0:.3f} f {f:g}, "
        f"stop x {xs0:g}..{xs1:g}, lambda {lam}",
        flush=True,
    )
    rows = []
    for Ra in [float(v) for v in a.stops.split(",")]:
        t1 = time.time()
        Cp = CppPair(a.nx, a.ny, 1e18, 10**9, 0.0, n_threads=a.nt, Tz=2)
        N = Cp.N
        pos = np.array(Cp.al[0].leaf_pos, float)
        eps = np.full((N, 7), a.Edn, np.int64)
        for i in range(7):
            m = pos + LV[i] / 2
            r = np.abs(m[:, 1])
            inl = (np.abs(m[:, 0]) <= T / 2) & (r < a.Rlens)
            eps[inl, i] = np.rint(a.Edn * (n0 - r[inl] ** 2 / (2 * f * T)) ** 2).astype(
                np.int64
            )
        Cp.al.pair_eps(0, eps, a.Edn)
        ry = np.abs(pos[:, 1])
        damp = np.ones(N)
        damp[(np.abs(pos[:, 0]) <= T / 2) & (ry >= a.Rlens)] = 0.5
        damp[(pos[:, 0] >= xs0) & (pos[:, 0] <= xs1) & (ry >= Ra)] = 0.5
        dep = np.maximum(
            np.abs(pos[:, 0]) - (a.nx - a.border), np.abs(pos[:, 1]) - (a.ny - a.border)
        )
        b = dep > 0
        damp[b] = np.minimum(damp[b], 1 - 0.3 * (dep[b] / a.border) ** 2)
        js = np.nonzero(damp < 1)[0].astype(np.int32)
        Cp.al.pair_screen(0, js, np.ascontiguousarray(damp[js]))
        jA = int(np.argmin(((pos - np.array([-L, 0.0, 0.0])) ** 2).sum(axis=1)))
        z = lambda q: np.zeros((N, q), np.int64)  # noqa: E731
        Cp.al.set_pair_state(0, z(7), z(12), z(3), np.zeros(N, np.int64))
        reg = np.nonzero(
            (pos[:, 2] == 0)
            & (
                ((pos[:, 0] > T / 2 + 2) & (pos[:, 0] < a.nx - a.border))
                | (pos[:, 0] == xpl)
            )
        )[0]
        Z = np.zeros(len(reg), complex)
        t0 = a.tend - a.nwin * a.P
        for t in range(a.tend):
            ramp = min(1.0, t / (2 * a.P))
            Cp.al.pair_add_p(
                0, jA, 6, 2 * int(round(a.amp * ramp * np.sin(om * t) / 2))
            )
            Cp.step(1)
            if t + 1 >= t0:
                Z += Cp.arr("p")[reg, 6].astype(float) * np.exp(-1j * om * (t + 1))
        P = pos[reg]
        I = np.abs(Z) ** 2
        img = P[:, 0] > T / 2 + 2
        ax = img & (P[:, 1] == 0)
        xf = P[ax, 0][int(np.argmax(I[ax]))]
        pl = P[:, 0] == xf
        w = fwhm(P[pl, 1], I[pl])
        Mg = xf / L
        line = P[:, 0] == xpl
        o = np.argsort(P[line, 1])
        th = theta50_1d(Z[line][o], float(np.diff(P[line, 1][o]).min()), k)
        s_obj = Ra / np.hypot(Ra, L + xs1)
        s_img = Ra / np.hypot(Ra, xf)
        NF = Ra**2 / (lam * (L + xs1))
        dxo = w / Mg
        rows.append((Ra, s_obj, dxo, th, s_img, w))
        print(
            f"  stop {Ra:4.0f} N_F {NF:5.2f}: sin eps obj {s_obj:.3f}; focus x {xf:.0f} (M {Mg:.3f}, image sin {s_img:.3f}); "
            f"image FWHM {w:.2f} (x sin_img / lambda {w * s_img / lam:.3f}); object dx {dxo:.2f}, dx sin_obj / lambda "
            f"{dxo * s_obj / lam:.3f} (slit .443, Heisenberg .5); theta50 in {th:.2f} deg, sin theta50 / sin eps "
            f"{np.sin(np.radians(th)) / s_obj:.3f}; {time.time() - t1:.0f}s",
            flush=True,
        )
    r = np.array(rows)
    if len(r) > 2:
        sx = np.polyfit(np.log(r[:, 1]), np.log(r[:, 2]), 1)[0]
        st = np.polyfit(np.log(r[:, 1]), np.log(np.sin(np.radians(r[:, 3]))), 1)[0]
        si = np.polyfit(np.log(r[:, 4]), np.log(r[:, 5]), 1)[0]
        print(
            f"slopes: object dx vs sin eps obj {sx:.3f} (-1); sin theta50 vs sin eps obj {st:.3f} (+1); "
            f"image FWHM vs image sin {si:.3f} (-1)"
        )


if __name__ == "__main__":
    main()
