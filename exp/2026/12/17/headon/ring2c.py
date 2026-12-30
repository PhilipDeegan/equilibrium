import argparse
import time

import numpy as np
from scipy.ndimage import gaussian_filter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ells", default="20")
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
    ap.add_argument("--amb", type=float, default=0.0)
    ap.add_argument("--rf", type=float, default=0.0)
    ap.add_argument("--band", type=int, default=0)
    ap.add_argument("--cb", type=float, default=0.4)
    ap.add_argument("--xi", type=float, default=6.0)
    ap.add_argument("--y0", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sponge", type=int, default=1)
    ap.add_argument("--kick", type=int, default=-1)
    ap.add_argument("--kamp", type=float, default=0.3)
    a = ap.parse_args()
    t0 = time.time()
    x = np.arange(a.n) - a.n // 2 + 0.5
    X, Y = np.meshgrid(x, x, indexing="ij")
    R = np.hypot(X, Y)
    P = np.arctan2(Y, X)
    bg = a.K * 0.5 * (1 - np.tanh((R - a.rc) / a.w))
    r0 = a.rc - a.dr0
    ells = [int(v) for v in a.ells.split(",")]
    M = len(ells)
    Fs, oms = [], []
    for l in ells:
        if l == 0:
            Fs.append(np.exp(-0.5 * (R / (0.4 * a.rc)) ** 2).astype(complex))
            oms.append(a.omf * 2.405 * np.sqrt(0.5) / (np.sqrt(1 + a.K) * a.rc))
        else:
            Fs.append(np.exp(-0.5 * ((R - r0) / a.sr) ** 2) * np.exp(1j * l * P))
            oms.append(a.omf * abs(l) * np.sqrt(0.5) / (np.sqrt(1 + a.K) * a.rc))
    if a.amb > 0:
        Fs.append(np.zeros_like(R, dtype=complex))
        oms.append(0.0)
    F = np.array(Fs)
    om = np.array(oms)[:, None, None]
    z = np.zeros_like(F)
    bE, bW, bN, bS, s = z.copy(), z.copy(), z.copy(), z.copy(), z.copy()
    E0 = a.N
    sp = 30
    edge = np.minimum.reduce([X - x.min(), x.max() - X, Y - x.min(), x.max() - Y])
    damp = (
        np.where(edge < sp, np.exp(-0.15 * ((sp - edge) / sp) ** 2), 1.0)
        if a.sponge
        else np.ones_like(R)
    )
    rng = np.random.default_rng(a.seed)
    Mr = M
    rho = np.zeros_like(R)
    resp = np.zeros_like(R)
    u = np.zeros_like(R)
    uo = np.zeros_like(R)
    hold = R < a.rc + 15
    print(
        f"ring2c: 2D TLM + resting stub, {M} component(s) sharing one index (lossless); imposed core n^2 = 1 + {a.K} (rc {a.rc}, w {a.w}) faded over {a.fade}; "
        f"components ell {ells} (ring at r {r0:.0f}; ell 0 = filled core), kicked at omega {np.round(om.ravel(), 4).tolist()} for {a.drive}, content N {a.N} split equally; content N {a.N}; response {'LIVE' if a.live else 'off'}: n^2 += min(cap {a.cap}, alpha {a.alpha} "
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
            tot0 = sum((abs(q[:Mr]) ** 2).sum(axis=(1, 2)) for q in (bE, bW, bN, bS, s))
            nrm = np.sqrt(a.N / Mr / tot0)[:, None, None]
            for q in (bE, bW, bN, bS, s):
                q[:Mr] *= nrm
            if a.amb > 0:
                for q in (bE, bW, bN, bS):
                    q[Mr] = rng.normal(size=R.shape) + 1j * rng.normal(size=R.shape)
                ea = sum((abs(q[Mr]) ** 2).sum() for q in (bE, bW, bN, bS))
                for q in (bE, bW, bN, bS):
                    q[Mr] *= np.sqrt(a.amb * a.N / ea)
            rho[:] = 0
        aW = np.roll(bE, 1, 1)
        aE = np.roll(bW, -1, 1)
        aS = np.roll(bN, 1, 2)
        aN = np.roll(bS, -1, 2)
        incm = abs(aW) ** 2 + abs(aE) ** 2 + abs(aS) ** 2 + abs(aN) ** 2
        Jxm = abs(aW) ** 2 - abs(aE) ** 2
        Jym = abs(aS) ** 2 - abs(aN) ** 2
        inc, Jx, Jy = incm.sum(0), Jxm.sum(0), Jym.sum(0)
        if a.live and t >= 0:
            src = inc + (abs(s) ** 2).sum(0)
            rho += (src - rho) * min(1.0, 1 / a.tau)
            if a.band:
                rs = np.maximum(0.0, rho - a.th)
                f = a.alpha * rs * (1 - rs / a.rf) if a.rf > 0 else a.alpha * rs
                kap = (a.cb / a.xi) ** 2
                lap = (
                    np.roll(u, 1, 0)
                    + np.roll(u, -1, 0)
                    + np.roll(u, 1, 1)
                    + np.roll(u, -1, 1)
                    - 4 * u
                )
                un = 2 * u - uo + a.cb**2 * lap - kap * (u - f)
                uo, u = u, un
                resp = np.clip(u, -a.y0, a.cap)
            elif t % 10 == 0:
                rs = np.maximum(0.0, gaussian_filter(rho, a.sm) - a.th)
                resp = (
                    np.minimum(a.cap, a.alpha * rs * (1 - rs / a.rf))
                    if a.rf > 0
                    else np.minimum(a.cap, a.alpha * rs)
                )
                resp = np.maximum(resp, -a.y0)
        if t == a.kick:
            ph = np.exp(
                1j
                * a.kamp
                * rng.normal()
                * np.cos(P - rng.uniform(0, 2 * np.pi))
                * R
                / a.rc
            )
            for q in (bE, bW, bN, bS, s):
                q[:Mr] *= ph
        fb = min(1.0, max(0.0, 1 - t / a.fade)) if a.fade > 0 else 1.0
        yv = 4 * np.maximum(0.0, fb * bg + a.y0 + resp)
        ry = np.sqrt(yv)
        V = 2 * (aW + aE + aS + aN + ry * s) / (4 + yv)
        bE, bW, bN, bS, s = V - aE, V - aW, V - aN, V - aS, ry * V - s
        if t >= 0 and t % a.every == 0:
            em = incm + abs(s) ** 2
            e = em.sum(0)
            Lzm = [(X * Jym[i] - Y * Jxm[i])[hold].sum() for i in range(len(Fs))]
            hm = [em[i][hold].sum() / (a.N / Mr) for i in range(Mr)] + (
                [em[Mr][hold].sum() / (a.amb * a.N)] if a.amb > 0 else []
            )
            Lz = sum(Lzm)
            prof = np.bincount(
                R.astype(int).ravel(), weights=resp.ravel()
            ) / np.maximum(np.bincount(R.astype(int).ravel()), 1)
            er = np.bincount(R.astype(int).ravel(), weights=e.ravel())
            rms = np.sqrt((er * np.arange(len(er)) ** 2).sum() / er.sum())
            ring = np.abs(R - np.argmax(prof)) < 1
            print(
                f"  t {t:6d}: core {fb:.2f} | total {e.sum() / E0:.6f} | held {em[:Mr].sum(0)[hold].sum() / E0:.4f} per comp {' '.join(f'{v:.3f}' for v in hm)} Lz per comp {' '.join(f'{v:+.1e}' for v in Lzm)} "
                f"rms {rms:5.1f} | self n^2-1 peak {prof.max():5.2f} at r {np.argmax(prof):3d} (azim sd {resp[ring].std():.2f}) | band E {0.5 * ((u - uo) ** 2 + a.cb**2 * ((np.roll(u, 1, 0) - u) ** 2 + (np.roll(u, 1, 1) - u) ** 2) + (a.cb / a.xi) ** 2 * u**2).sum():.3e} | {time.time() - t0:.0f}s",
                flush=True,
            )
        for q in (bE, bW, bN, bS):
            q *= damp


if __name__ == "__main__":
    main()
