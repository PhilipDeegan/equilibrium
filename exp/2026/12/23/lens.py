"""Heisenberg's microscope, position side: a point source imaged through a graded-index lens of aperture R.

Lens: slab |x| <= T/2, index n(r) = n0 - r^2 / (2 f T) for r < R (pair_eps, eps = n^2), absorbing outside r >= R
(pair_screen); absorbing borders. A at x = -L, f = L / 2 -> image near x = +L. The image spot's full width at half
maximum (intensity, across the axis) against the Airy value 0.514 lambda / sin(eps), sin(eps) = R / sqrt(R^2 + L^2):
the microscope's dx ~ lambda / (2 sin eps).
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../21"))

from cpppair import CppPair  # noqa: E402

LV = np.array(
    [[1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1], [2, 0, 0], [0, 2, 0], [0, 0, 2]],
    float,
)


def fwhm(z, I):
    o = np.argsort(z)
    z, I = z[o], I[o]
    i0 = int(np.argmax(I))
    h = I[i0] / 2
    out = []
    for step in (1, -1):
        i = i0
        while 0 <= i + step < len(I) and I[i + step] > h:
            i += step
        j = i + step
        if not (0 <= j < len(I)):
            return float("nan")
        out.append(z[i] + (h - I[i]) / (I[j] - I[i]) * (z[j] - z[i]))
    return abs(out[0] - out[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--L", type=int, default=40)
    ap.add_argument("--T", type=int, default=16)
    ap.add_argument("--Rs", default="8,12,16,20")
    ap.add_argument("--P", type=int, default=36)
    ap.add_argument("--Edn", type=int, default=256)
    ap.add_argument("--border", type=int, default=16)
    ap.add_argument("--amp", type=float, default=1e7)
    ap.add_argument("--tend", type=int, default=480)
    ap.add_argument("--nwin", type=int, default=4)
    ap.add_argument("--nt", type=int, default=8)
    a = ap.parse_args()
    n, L, T = a.n, a.L, a.T
    f = L / 2
    om = 2 * np.pi / a.P
    print(
        f"lens: box {2 * n}^3, A x {-L}, lens |x| <= {T / 2:g} f {f:g}, drive period {a.P}",
        flush=True,
    )
    for R in [float(v) for v in a.Rs.split(",")]:
        t1 = time.time()
        Cp = CppPair(n, n, 1e18, 10**9, 0.0, n_threads=a.nt)
        N = Cp.N
        pos = np.array(Cp.al[0].leaf_pos, float)
        n0 = 1 + R**2 / (2 * f * T)
        eps = np.full((N, 7), a.Edn, np.int64)
        for i in range(7):
            m = pos + LV[i] / 2
            r = np.sqrt(m[:, 1] ** 2 + m[:, 2] ** 2)
            inl = (np.abs(m[:, 0]) <= T / 2) & (r < R)
            nr = n0 - r[inl] ** 2 / (2 * f * T)
            eps[inl, i] = np.rint(a.Edn * nr**2).astype(np.int64)
        Cp.al.pair_eps(0, eps, a.Edn)
        rp = np.sqrt(pos[:, 1] ** 2 + pos[:, 2] ** 2)
        scr = (np.abs(pos[:, 0]) <= T / 2) & (rp >= R)
        damp = np.where(scr, 0.5, 1.0)
        edge = n - a.border
        depth = np.maximum.reduce([np.abs(pos[:, c]) - edge for c in range(3)])
        bord = depth > 0
        damp = np.where(bord, np.minimum(damp, 1 - 0.3 * (depth / a.border) ** 2), damp)
        js = np.nonzero(damp < 1)[0].astype(np.int32)
        Cp.al.pair_screen(0, js, np.ascontiguousarray(damp[js]))
        jA = int(np.argmin(((pos - np.array([-L, 0.0, 0.0])) ** 2).sum(axis=1)))
        z = lambda k: np.zeros((N, k), np.int64)  # noqa: E731
        Cp.al.set_pair_state(0, z(7), z(12), z(3), np.zeros(N, np.int64))
        reg = np.nonzero((pos[:, 0] > T / 2 + 2) & (pos[:, 0] < edge) & (rp < 40))[0]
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
        I = np.abs(Z) ** 2
        P = pos[reg]
        ax = (P[:, 1] == 0) & (P[:, 2] == 0)
        xs = P[ax, 0]
        xf = xs[int(np.argmax(I[ax]))]
        oa = np.argsort(xs)
        print(
            "    axis I / max: "
            + " ".join(
                f"{x:.0f}:{v:.2f}"
                for x, v in zip(xs[oa][::2], (I[ax][oa] / I[ax].max())[::2])
            ),
            flush=True,
        )
        # wavelength from the phase along the axis between lens and focus
        sel = ax & (P[:, 0] > T / 2 + 4) & (P[:, 0] < xf - 4)
        o = np.argsort(P[sel, 0])
        lam = (
            2
            * np.pi
            / abs(np.polyfit(P[sel, 0][o], np.unwrap(np.angle(Z[sel][o])), 1)[0])
            if sel.sum() > 3
            else float("nan")
        )
        pl = P[:, 0] == xf
        wz = fwhm(P[pl & (P[:, 1] == 0), 2], I[pl & (P[:, 1] == 0)])
        wy = fwhm(P[pl & (P[:, 2] == 0), 1], I[pl & (P[:, 2] == 0)])
        Li = xf - 0.0
        s_obj = R / np.sqrt(R**2 + L**2)
        s_img = R / np.sqrt(R**2 + Li**2)
        airy = 0.514 * lam / s_img
        print(
            f"  R {R:4.0f}: n0 {n0:.3f}, focus x {xf:.0f}, lambda {lam:.2f}; spot FWHM z {wz:.2f} y {wy:.2f}; "
            f"sin eps object {s_obj:.3f} image {s_img:.3f}; Airy 0.514 lambda / sin {airy:.2f}; "
            f"FWHM / (lambda / sin) z {wz * s_img / lam:.3f} y {wy * s_img / lam:.3f}; {time.time() - t1:.0f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
