"""Many hops: a pulse narrow across its travel (Gaussian in y, z), free pair field (no clip), its transverse width vs
distance at several wavelengths and one starting width.

Wave optics (Fresnel): energy rms width s(d) = s0 sqrt(1 + (d / zR)^2), zR = 4 pi s0^2 / lambda, so the far growth
ds/dd = lambda / (4 pi s0) is proportional to lambda. Substrate diamonds: growth independent of lambda; a breathing
(periodic) width would be a repeated structure along the route.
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
WV = np.array([3, 3, 3, 3, 1, 1, 1], float)


def run(lam, s0, a):
    nx, T = a.nx, a.T
    Cp = CppPair(nx, T, 1e18, 10**9, 0.0, n_threads=a.nt)
    N = Cp.N
    pos = np.array(Cp.al[0].leaf_pos, float)
    Lx, Lt = 2 * nx, 2 * T
    x0, yc = a.x0, float(T)
    pol = np.array([0.0, 1.0, 0.0])
    sig = a.sigx * lam
    # amplitude Gaussian across: energy rms s0 -> amplitude rms s0 sqrt 2
    sa = s0 * np.sqrt(2.0)
    p = np.zeros((N, 7), np.int64)
    for i in range(7):
        m = pos + LV[i] / 2
        dy = (m[:, 1] - yc + Lt / 2) % Lt - Lt / 2
        dz = (m[:, 2] - yc + Lt / 2) % Lt - Lt / 2
        dx = (m[:, 0] - x0 + Lx / 2) % Lx - Lx / 2
        amp = (
            a.amp
            * np.exp(-(dx**2) / (2 * sig**2))
            * np.cos(2 * np.pi * dx / lam)
            * np.exp(-(dy**2 + dz**2) / (2 * sa**2))
        )
        p[:, i] = 2 * np.rint(amp * float(pol @ LV[i]) / 2).astype(np.int64)
    zero = lambda k: np.zeros((N, k), np.int64)  # noqa: E731
    Cp.al.set_pair_state(0, p, zero(12), zero(3), np.zeros(N, np.int64))
    dxs = (pos[:, 0] - x0 + Lx / 2) % Lx - Lx / 2
    dys = (pos[:, 1] - yc + Lt / 2) % Lt - Lt / 2
    dzs = (pos[:, 2] - yc + Lt / 2) % Lt - Lt / 2

    def energy():
        pp = Cp.arr("p").astype(float)
        CC = Cp.arr("C").astype(float)
        return (WV[None, :] * pp**2).sum(axis=1) + (CC**2).sum(axis=1)

    # split: free until the halves separate, keep the right-moving half (x > x0)
    Cp.step(a.split)
    keep = dxs > 0
    st = {k: Cp.arr(k) * keep[:, None] for k in ["p", "C", "V"]}
    Cp.al.set_pair_state(
        0,
        *[np.ascontiguousarray(st[k], dtype=np.int64) for k in ["p", "C", "V"]],
        np.zeros(N, np.int64),
    )
    rows = []
    t = a.split
    while True:
        e = energy()
        E = e.sum()
        xc = (e * dxs).sum() / E
        sy = np.sqrt((e * dys**2).sum() / E)
        sz = np.sqrt((e * dzs**2).sum() / E)
        rows.append((t, xc, sy, sz, E))
        if xc > a.dmax or t > a.tmax:
            break
        Cp.step(a.every)
        t += a.every
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lams", default="8,12,16")
    ap.add_argument("--s0", type=float, default=8.0)
    ap.add_argument("--nx", type=int, default=160)
    ap.add_argument("--T", type=int, default=80)
    ap.add_argument("--x0", type=float, default=60.0)
    ap.add_argument(
        "--sigx",
        type=float,
        default=1.0,
        help="pulse length (Gaussian rms) in wavelengths",
    )
    ap.add_argument("--amp", type=float, default=1e6)
    ap.add_argument("--split", type=int, default=80)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--dmax", type=float, default=140.0)
    ap.add_argument("--tmax", type=int, default=600)
    ap.add_argument("--nt", type=int, default=8)
    a = ap.parse_args()
    print(
        f"beam: box {2 * a.nx} x {2 * a.T}^2, s0 {a.s0} (energy rms across), pulse rms {a.sigx} lambda",
        flush=True,
    )
    for lam in [float(v) for v in a.lams.split(",")]:
        t0 = time.time()
        rows = run(lam, a.s0, a)
        zR = 4 * np.pi * a.s0**2 / lam
        r0 = rows[0]
        print(
            f"lambda {lam:g}: Fresnel zR {zR:.1f}, far growth lambda / (4 pi s0) {lam / (4 * np.pi * a.s0):.4f}; "
            f"{time.time() - t0:.0f}s",
            flush=True,
        )
        for t, xc, sy, sz, E in rows:
            d = xc - r0[1]
            sF = rows[0][2] * np.sqrt(1 + (d / zR) ** 2)
            print(
                f"  t {t:4d} x {xc:7.2f} d {d:7.2f}: s_y {sy:6.3f} s_z {sz:6.3f} (Fresnel from the first row "
                f"{sF:6.3f}); E {E / r0[4]:.5f}",
                flush=True,
            )
        ds = [(r[1] - rows[-3][1]) for r in rows[-1:]]
        if len(rows) > 4:
            g = (rows[-1][2] - rows[-4][2]) / (rows[-1][1] - rows[-4][1])
            print(
                f"  late growth ds_y/dd {g:.4f}; speed {(rows[-1][1] - rows[0][1]) / (rows[-1][0] - rows[0][0]):.4f}"
                f" per step",
                flush=True,
            )
        del ds


if __name__ == "__main__":
    main()
