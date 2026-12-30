import argparse
import time

import numpy as np
from scipy.sparse.linalg import cg

from big_antenna import HEX
from ops import lattice


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=56)
    ap.add_argument("--l", type=int, nargs="+", default=[2, 4, 8, 12])
    ap.add_argument("--s", type=float, nargs="+", default=[0.0, 0.8])
    ap.add_argument("--lam", type=float, default=8)
    ap.add_argument("--w", type=float, default=2.5)
    ap.add_argument("--R", type=float, default=8)
    ap.add_argument("--sponge", type=int, default=8)
    ap.add_argument("--tend", type=float, default=100)
    ap.add_argument("--dt", type=float, default=0.1)
    ap.add_argument("--standing", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    n = a.n
    C, G, i = lattice(n)
    CT = C.T.tocsr()
    N = n**3
    H = np.array(HEX, float)
    c = n / 2
    pos = i.astype(float) - c + 0.25
    mid = np.repeat(pos, 8, axis=0) + np.tile(H / 4, (N, 1))
    hdir = np.tile(H / np.sqrt(3), (N, 1))
    rb = np.repeat(i.astype(float), 8, axis=0) + np.tile(H / 4, (N, 1))
    de = np.min(np.minimum(rb, n - rb), axis=1)
    dp = np.min(
        np.minimum(
            np.tile(i.astype(float), (24, 1)), n - np.tile(i.astype(float), (24, 1))
        ),
        axis=1,
    )
    db = np.exp(-0.5 * np.clip((a.sponge - de) / a.sponge, 0, 1) ** 2 * a.dt)
    dpl = np.exp(-0.5 * np.clip((a.sponge - dp) / a.sponge, 0, 1) ** 2 * a.dt)
    f = np.fft.fftfreq(n) * 2 * np.pi
    KX, KY, KZ = np.meshgrid(f, f, f, indexing="ij")
    Kf = np.exp(-(KX**2 + KY**2 + KZ**2) * (a.R / 2) ** 2)
    GtG = (G.T @ G).tocsr()

    def divfree(E):
        x, _ = cg(GtG, G.T @ E, rtol=1e-10, maxiter=4000)
        return E - G @ x

    def smooth(x):
        return np.fft.ifftn(np.fft.fftn(x.reshape(n, n, n)) * Kf).real.reshape(-1)

    def rhobar(E):
        return smooth((E.reshape(N, 8) ** 2).sum(1))

    def factor(E, kap, m):
        rb = rhobar(E)
        return np.repeat(1 - m * smooth(kap * rb / (1 + kap * rb)), 8)

    CtC = (CT @ C).tocsr()
    print(
        f"ring modes: E_z ~ exp(-((rho-a)^2+z^2)/2w^2) x cos/sin(l phi), lambda along ring {a.lam} (a = l lambda/2pi), "
        f"w {a.w}; {'standing' if a.standing else 'rotating'}; SATURABLE self-focusing: c^2 factor 1 - m K*(k rhobar/(1+k rhobar)) in [1-m, 1], k rhobar_peak(0) = 1, s = m (R {a.R}); sponge {a.sponge}; "
        f"box {n}^3; retained = energy within 3w of the ring / initial total",
        flush=True,
    )
    for l in a.l:
        rad = l * a.lam / (2 * np.pi)
        rho = np.hypot(mid[:, 0], mid[:, 1])
        ph = np.arctan2(mid[:, 1], mid[:, 0])
        env = np.exp(-((rho - rad) ** 2 + mid[:, 2] ** 2) / (2 * a.w**2))
        E0 = divfree(env * np.cos(l * ph) * hdir[:, 2])
        S0 = divfree(env * np.sin(l * ph) * hdir[:, 2])
        nrm = np.abs(E0).max()
        E0 /= nrm
        S0 /= nrm
        w = np.sqrt((E0 @ (CtC @ E0)) / (E0 @ E0))
        if a.standing:
            B0 = np.zeros(C.shape[0])
        else:
            psi, _ = cg(CtC, w * S0, rtol=1e-8, maxiter=3000)
            B0 = C @ psi
        sp = np.hypot(np.hypot(pos[:, 0], pos[:, 1]) - rad, pos[:, 2])
        torus = sp <= 3 * a.w
        tp = np.tile(torus, 24)
        rb0 = rhobar(E0).max()
        for s in a.s:
            kap = 1 / rb0
            E, B = E0.copy(), B0.copy()
            tot0 = 0.5 * (E @ E + B @ B)
            rows = []
            for st in range(int(a.tend / a.dt) + 1):
                if st % int(10 / a.dt) == 0:
                    eb = 0.5 * (E.reshape(N, 8) ** 2).sum(1)
                    rows.append(
                        (st * a.dt, (eb[torus].sum() + 0.5 * (B[tp] ** 2).sum()) / tot0)
                    )
                fac = factor(E, kap, s)
                B -= 0.5 * a.dt * (C @ (E * fac))
                E += a.dt * (CT @ B)
                fac = factor(E, kap, s)
                B -= 0.5 * a.dt * (C @ (E * fac))
                E *= db
                B *= dpl
            r = np.array(rows)
            ok = (r[:, 0] >= 20) & (r[:, 1] > 1e-6)
            rate = (
                -np.polyfit(r[ok, 0], np.log(r[ok, 1]), 1)[0]
                if ok.sum() > 2
                else np.nan
            )
            print(
                f"  l {l:2d} (radius {rad:4.1f}, omega {w:.3f}) s {s:.1f}: retained every 10: "
                + " ".join(f"{x:.3f}" for _, x in rows)
                + f" | decay rate (t>=20) {rate:.4f} per time, lifetime "
                f"{1 / rate if rate > 0 else np.inf:.0f} | {time.time() - t0:.0f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
