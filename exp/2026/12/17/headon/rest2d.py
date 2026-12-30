import argparse
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, default=32.0)
    ap.add_argument("--sig", type=float, default=2.0)
    ap.add_argument("--wid", type=float, default=2.0)
    ap.add_argument("--N", type=float, default=64.0)
    ap.add_argument("--alpha", type=float, default=200.0)
    ap.add_argument("--th", type=float, default=0.002)
    ap.add_argument("--cap", type=float, default=15.0)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--nx", type=int, default=480)
    ap.add_argument("--ny", type=int, default=360)
    ap.add_argument("--T", type=int, default=6000)
    ap.add_argument("--every", type=int, default=500)
    ap.add_argument("--single", type=int, default=0)
    ap.add_argument("--off", type=float, default=0.0)
    ap.add_argument("--save", default="")
    a = ap.parse_args()
    t0 = time.time()
    x = np.arange(a.nx) - a.nx // 2
    y = np.arange(a.ny) - a.ny // 2
    X, Y = np.meshgrid(x, y, indexing="ij")
    k = 2 * np.pi / a.lam
    sg, wd = a.sig * a.lam, a.wid * a.lam
    D = int(3 * sg) + 10
    f = lambda x0, y0: np.exp(-0.5 * ((X - x0) / sg) ** 2 - 0.5 * ((Y - y0) / wd) ** 2)
    z = np.zeros((a.nx, a.ny), complex)
    bE, bW, bN, bS, s = z.copy(), z.copy(), z.copy(), z.copy(), z.copy()
    bE += f(-D, a.off) * np.exp(1j * k * X)
    bE *= np.sqrt(a.N / (abs(bE) ** 2).sum())
    if not a.single:
        bW += f(D, -a.off) * np.exp(-1j * k * X)
        bW *= np.sqrt(a.N / (abs(bW) ** 2).sum())
    E0 = sum((abs(q) ** 2).sum() for q in (bE, bW, bN, bS, s))
    Dav = np.zeros((a.nx, a.ny))
    R2 = X**2 + Y**2
    sp = 40
    edge = np.minimum.reduce([X - x.min(), x.max() - X, Y - y.min(), y.max() - Y])
    damp = np.where(edge < sp, np.exp(-0.15 * ((sp - edge) / sp) ** 2), 1.0)
    print(
        f"rest2d: 2D TLM shunt node + resting stub (lossless for any y); beams lam {a.lam}, length sigma {a.sig} lam, width {a.wid} lam, "
        f"N {a.N} each, {'single' if a.single else 'head-on'} (offset +-{a.off}); n^2 = 1 + min(cap {a.cap}, alpha {a.alpha} ((D - th {a.th})+ + |s|^2)), "
        f"D = incoming - |net incoming flow|; grid {a.nx}x{a.ny}, edge sponge {sp}",
        flush=True,
    )
    Rh = 2 * sg
    for t in range(a.T + 1):
        aW = np.roll(bE, 1, 0)
        aE = np.roll(bW, -1, 0)
        aS = np.roll(bN, 1, 1)
        aN = np.roll(bS, -1, 1)
        inc = abs(aW) ** 2 + abs(aE) ** 2 + abs(aS) ** 2 + abs(aN) ** 2
        Jx = abs(aW) ** 2 - abs(aE) ** 2
        Jy = abs(aS) ** 2 - abs(aN) ** 2
        Dn = inc - np.sqrt(Jx**2 + Jy**2)
        Dav = Dn if a.tau <= 1 else Dav + (Dn - Dav) / a.tau
        n2 = 1 + np.minimum(
            a.cap, a.alpha * (np.maximum(0.0, Dav - a.th) + abs(s) ** 2)
        )
        yv = 4 * (n2 - 1)
        ry = np.sqrt(yv)
        V = 2 * (aW + aE + aS + aN + ry * s) / (4 + yv)
        bE, bW, bN, bS, s = V - aE, V - aW, V - aN, V - aS, ry * V - s
        if t % a.every == 0:
            e = abs(aW) ** 2 + abs(aE) ** 2 + abs(aS) ** 2 + abs(aN) ** 2 + abs(s) ** 2
            tot = e.sum()
            m = R2 < Rh**2
            Lz = (X * Jy - Y * Jx)[m]
            up = (X * Jy - Y * Jx)[m & (Y > 0)].sum()
            dn = (X * Jy - Y * Jx)[m & (Y < 0)].sum()
            print(
                f"  t {t:6d}: total {tot / E0:.6f} | within r<{Rh:.0f}: {e[m].sum() / E0:.4f} (rest {(abs(s[m]) ** 2).sum() / max(e[m].sum(), 1e-300):.2f}) | "
                f"n max {np.sqrt(n2.max()):.2f} | circulation upper {up:+.3e} lower {dn:+.3e} | {time.time() - t0:.0f}s",
                flush=True,
            )
        for q in (bE, bW, bN, bS):
            q *= damp
    if a.save:
        np.savez_compressed(a.save, e=e, n2=n2, Jx=Jx, Jy=Jy, s=abs(s) ** 2)


if __name__ == "__main__":
    main()
