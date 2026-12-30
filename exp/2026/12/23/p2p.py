"""Point to point: the region the route from A to B uses, by reciprocity, on the free pair field (no clip).

A steady wave is driven on one y link at A, its complex amplitude locked in at every link; the same from B. The Born
sensitivity of the signal at B to a scatterer at x is M(x) = sum_links psi_A psi_B: its phase is k d on the segment
AB and advances by k (dA + dB - d) off it. The first Fresnel zone (phase advance < pi) is, in wave optics, the
ellipsoid with foci A, B: half-width at axial offset u from the midpoint b sqrt(1 - u^2 / a^2), a = (d + lambda / 2) / 2,
b^2 = a^2 - d^2 / 4 (~ sqrt(lambda s (d - s) / d)); straight cones would grow linearly from each end.
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../21"))

from cpppair import CppPair  # noqa: E402


def lockin(n, src, a, screen=None):
    Cp = CppPair(n, n, 1e18, 10**9, 0.0, n_threads=a.nt)
    N = Cp.N
    om = 2 * np.pi / a.P
    t_end = a.tend
    t0 = t_end - a.nwin * a.P
    Z = np.zeros((N, 7), complex)
    zero = lambda k: np.zeros((N, k), np.int64)  # noqa: E731
    Cp.al.set_pair_state(0, zero(7), zero(12), zero(3), np.zeros(N, np.int64))
    if screen is not None and len(screen):
        Cp.al.pair_screen(0, np.ascontiguousarray(screen, dtype=np.int32))
    for t in range(t_end):
        ramp = min(1.0, t / (a.ramp * a.P))
        v = 2 * int(round(a.amp * ramp * np.sin(om * t) / 2))
        Cp.al.pair_add_p(0, src, 5, v)
        Cp.step(1)
        if t + 1 >= t0:
            Z += Cp.arr("p").astype(float) * np.exp(-1j * om * (t + 1))
    return Z, Cp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=80, help="box 2n per side")
    ap.add_argument("--d", type=int, default=48)
    ap.add_argument("--P", type=int, default=24, help="drive period in steps")
    ap.add_argument("--amp", type=float, default=1e7)
    ap.add_argument("--ramp", type=float, default=2.0, help="periods")
    ap.add_argument("--tend", type=int, default=320)
    ap.add_argument("--nwin", type=int, default=4)
    ap.add_argument("--nt", type=int, default=8)
    ap.add_argument(
        "--R",
        type=float,
        default=0.0,
        help="hole radius in the mid-plane screen (0: no screen)",
    )
    a = ap.parse_args()
    n = a.n
    probe = CppPair(n, n, 1e18, 10**9, 0.0, n_threads=1)
    pos = np.array(probe.al[0].leaf_pos, float)
    del probe
    scr = None
    if a.R > 0:
        rp2 = pos[:, 1] ** 2 + pos[:, 2] ** 2
        scr = np.nonzero(((pos[:, 0] == 0) | (pos[:, 0] == -1)) & (rp2 >= a.R**2))[0]
    c = 0.0  # the box spans [-n, n)

    def site(x):
        return int(np.argmin(((pos - np.array([x, c, c])) ** 2).sum(axis=1)))

    jA, jB = site(c - a.d / 2), site(c + a.d / 2)
    xA, xB = pos[jA, 0], pos[jB, 0]
    d = xB - xA
    t1 = time.time()
    ZA, CA = lockin(n, jA, a, scr)
    ZB, _ = lockin(n, jB, a, scr)
    st = CA.stats()
    print(
        f"p2p: box {2 * n}^3, hole R {a.R:g} (screen sites {0 if scr is None else len(scr)}), A x {xA:.0f}, B x {xB:.0f}, d {d:.0f}, drive period {a.P} steps, lock-in steps "
        f"{a.tend - a.nwin * a.P}..{a.tend}; books {st['books']:.3e}; {time.time() - t1:.0f}s",
        flush=True,
    )
    M = (ZA * ZB).sum(axis=1)
    yA = pos[jA, 1]
    pl = (
        np.abs(pos[:, 1] - yA) < 0.5
    )  # the xz plane through A, B (the y dipole radiates fully in it)
    # wavenumber from A's phase along the axis beyond B
    ax = pl & (np.abs(pos[:, 2] - c) < 0.5)
    amp_ax = ZA[:, 5]
    xs_ax = pos[ax, 0]
    o = np.argsort(xs_ax)
    sel = (xs_ax[o] > xB + 4) & (xs_ax[o] < xB + 24)
    ph = np.unwrap(np.angle(amp_ax[ax][o][sel]))
    k = -np.polyfit(xs_ax[o][sel], ph, 1)[0]
    lam = 2 * np.pi / abs(k)
    print(f"  wavelength from A's phase beyond B: {lam:.3f} (k {k:.4f})", flush=True)
    A_ = (d + lam / 2) / 2
    b = np.sqrt(A_**2 - d**2 / 4)
    print(
        f"  ellipsoid: a {A_:.2f} b {b:.2f}; vertices {lam / 4:.2f} beyond A and B",
        flush=True,
    )
    print(
        "   s (from A)   zone half-width (lattice)   ellipsoid   cone (lin. from nearer end, same mid width)"
    )
    for s in np.arange(-8, d + 9, 4):
        x = xA + s
        sl = pl & (np.abs(pos[:, 0] - x) < 0.5)
        if sl.sum() < 4:
            continue
        zz = pos[sl, 2] - c
        Ms = M[sl]
        oz = np.argsort(zz)
        zz, Ms = zz[oz], Ms[oz]
        i0 = int(np.argmin(np.abs(zz)))
        ref = np.angle(Ms[i0])
        w = []
        for sgn in (1, -1):
            idx = range(i0, len(zz)) if sgn > 0 else range(i0, -1, -1)
            phs = np.unwrap([np.angle(Ms[i]) - ref for i in idx])
            zs = [zz[i] for i in idx]
            hit = np.nonzero(np.abs(phs) >= np.pi)[0]
            if len(hit):
                h = hit[0]
                f = (np.pi - abs(phs[h - 1])) / (abs(phs[h]) - abs(phs[h - 1]))
                w.append(abs(zs[h - 1] + f * (zs[h] - zs[h - 1])))
        u = s - d / 2
        ell = b * np.sqrt(max(0.0, 1 - u**2 / A_**2))
        cone = (a.R if a.R > 0 else b) * max(0.0, min(s, d - s)) / (d / 2)
        i_ax = i0
        mag = np.abs(Ms) / max(np.abs(Ms[i_ax]), 1e-300)
        outz = np.nonzero((mag < 0.5) & (zz > zz[i_ax]))[0]
        hm = zz[outz[0]] - zz[i_ax] if len(outz) else float("nan")
        ws = f"{np.mean(w):7.2f} (+z {w[0]:.2f})" if w else "   none"
        print(
            f"   {s:5.0f}        {ws:28s} {ell:7.2f}      {cone:7.2f}     |M| half-width {hm:6.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
