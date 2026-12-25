import argparse
import time

import numpy as np
from scipy.ndimage import gaussian_filter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ell", type=int, default=11)
    ap.add_argument("--K", type=float, default=8.0)
    ap.add_argument("--rc", type=float, default=40.0)
    ap.add_argument("--w", type=float, default=4.0)
    ap.add_argument("--N", type=float, default=64.0)
    ap.add_argument("--alpha", type=float, default=250.0)
    ap.add_argument("--cap", type=float, default=15.0)
    ap.add_argument("--th", type=float, default=0.0)
    ap.add_argument("--src", default="e")
    ap.add_argument("--tau", type=float, default=200.0)
    ap.add_argument("--sm", type=float, default=2.0)
    ap.add_argument("--fade", type=int, default=3000)
    ap.add_argument("--live", type=int, default=1)
    ap.add_argument("--n", type=int, default=220)
    ap.add_argument("--T", type=int, default=20000)
    ap.add_argument("--every", type=int, default=2000)
    ap.add_argument("--rot", type=float, default=1.0)
    ap.add_argument("--sr", type=float, default=8.0)
    ap.add_argument("--drive", type=int, default=1500)
    ap.add_argument("--om", type=float, default=0.0)
    ap.add_argument("--omf", type=float, default=1.15)
    ap.add_argument("--dr0", type=float, default=10.0)
    a = ap.parse_args()
    t0 = time.time()
    x = np.arange(a.n) - a.n // 2 + 0.5
    X, Y = np.meshgrid(x, x, indexing="ij")
    R = np.hypot(X, Y)
    P = np.arctan2(Y, X)
    bg = a.K * 0.5 * (1 - np.tanh((R - a.rc) / a.w))
    r0 = a.rc - a.dr0
    F = np.exp(-0.5 * ((R - r0) / a.sr) ** 2) * np.exp(1j * a.ell * P)
    z = np.zeros_like(F)
    bE, bW, bN, bS, s = z.copy(), z.copy(), z.copy(), z.copy(), z.copy()
    om = a.om or a.omf * a.ell * np.sqrt(0.5) / (np.sqrt(1 + a.K) * a.rc)
    E0 = a.N
    sp = 30
    edge = np.minimum.reduce([X - x.min(), x.max() - X, Y - x.min(), x.max() - Y])
    damp = np.where(edge < sp, np.exp(-0.15 * ((sp - edge) / sp) ** 2), 1.0)
    rho = np.zeros_like(R)
    resp = np.zeros_like(R)
    hold = R < a.rc + 15
    print(
        f"ring2d: 2D TLM + resting stub (lossless); imposed core n^2 = 1 + {a.K} (rc {a.rc}, w {a.w}) faded to 0 over {a.fade}; seed ring ell {a.ell} "
        f"at r {r0:.0f}, driven at omega {om:.4f} for {a.drive} then free; content N {a.N}; response {'LIVE' if a.live else 'off'}: n^2 += min(cap {a.cap}, alpha {a.alpha} "
        f"(src {a.src} averaged tau {a.tau}, smoothed {a.sm}) - th {a.th}); grid {a.n}^2",
        flush=True,
    )
    Td = a.drive
    for t in range(-Td, a.T + 1):
        if t < 0:
            g = np.sin(np.pi * (t + Td) / Td) ** 2 * np.exp(-1j * om * t) * 0.05
            for q in (bE, bW, bN, bS):
                q += g * F
        if t == 0:
            tot0 = sum((abs(q) ** 2).sum() for q in (bE, bW, bN, bS, s))
            nrm = np.sqrt(a.N / tot0)
            bE, bW, bN, bS, s = (q * nrm for q in (bE, bW, bN, bS, s))
            rho[:] = 0
        aW = np.roll(bE, 1, 0)
        aE = np.roll(bW, -1, 0)
        aS = np.roll(bN, 1, 1)
        aN = np.roll(bS, -1, 1)
        inc = abs(aW) ** 2 + abs(aE) ** 2 + abs(aS) ** 2 + abs(aN) ** 2
        Jx = abs(aW) ** 2 - abs(aE) ** 2
        Jy = abs(aS) ** 2 - abs(aN) ** 2
        if a.live and t >= 0:
            src = (
                inc + abs(s) ** 2
                if a.src == "e"
                else inc - np.sqrt(Jx**2 + Jy**2) + abs(s) ** 2
            )
            rho += (src - rho) * min(1.0, 1 / a.tau)
            if t % 10 == 0:
                resp = np.minimum(
                    a.cap, a.alpha * np.maximum(0.0, gaussian_filter(rho, a.sm) - a.th)
                )
        fb = min(1.0, max(0.0, 1 - t / a.fade)) if a.fade > 0 else 1.0
        yv = 4 * (fb * bg + resp)
        ry = np.sqrt(yv)
        V = 2 * (aW + aE + aS + aN + ry * s) / (4 + yv)
        bE, bW, bN, bS, s = V - aE, V - aW, V - aN, V - aS, ry * V - s
        if t >= 0 and t % a.every == 0:
            e = inc + abs(s) ** 2
            Lz = (X * Jy - Y * Jx)[hold].sum()
            prof = np.bincount(
                R.astype(int).ravel(), weights=resp.ravel()
            ) / np.maximum(np.bincount(R.astype(int).ravel()), 1)
            er = np.bincount(R.astype(int).ravel(), weights=e.ravel())
            rms = np.sqrt((er * np.arange(len(er)) ** 2).sum() / er.sum())
            ring = np.abs(R - np.argmax(prof)) < 1
            print(
                f"  t {t:6d}: core {fb:.2f} | total {e.sum() / E0:.6f} | held {e[hold].sum() / E0:.4f} rest {(abs(s[hold]) ** 2).sum() / max(e[hold].sum(), 1e-300):.2f} "
                f"rms {rms:5.1f} | Lz {Lz:+.3e} | self n^2-1 peak {prof.max():5.2f} at r {np.argmax(prof):3d} (azim sd {resp[ring].std():.2f}) | {time.time() - t0:.0f}s",
                flush=True,
            )
        for q in (bE, bW, bN, bS):
            q *= damp


if __name__ == "__main__":
    main()
