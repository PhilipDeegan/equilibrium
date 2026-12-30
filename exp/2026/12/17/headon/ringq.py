import argparse
import time

import numpy as np


def lap(u):
    return (
        np.roll(u, 1, 0)
        + np.roll(u, -1, 0)
        + np.roll(u, 1, 1)
        + np.roll(u, -1, 1)
        - 4 * u
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ells", default="11,-11")
    ap.add_argument("--K", type=float, default=8.0)
    ap.add_argument("--rc", type=float, default=40.0)
    ap.add_argument("--w", type=float, default=4.0)
    ap.add_argument("--N", type=float, default=64.0)
    ap.add_argument("--n", type=int, default=380)
    ap.add_argument("--T", type=int, default=12000)
    ap.add_argument("--every", type=int, default=1000)
    ap.add_argument("--sr", type=float, default=5.0)
    ap.add_argument("--dr0", type=float, default=4.0)
    ap.add_argument("--drive", type=int, default=120)
    ap.add_argument("--omf", type=float, default=1.25)
    ap.add_argument("--fade", type=int, default=3000)
    ap.add_argument("--y0", type=float, default=0.5)
    ap.add_argument("--cb", type=float, default=0.4)
    ap.add_argument("--xi", type=float, default=3.0)
    ap.add_argument("--m", type=float, default=0.1)
    ap.add_argument("--live", type=int, default=1)
    ap.add_argument("--charge", type=int, default=1)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--bsponge", type=int, default=1)
    ap.add_argument("--sponge", type=int, default=1)
    ap.add_argument("--trapK", type=float, default=0.0)
    ap.add_argument("--trapR", type=float, default=120.0)
    ap.add_argument("--strapK", type=float, default=0.0)
    a = ap.parse_args()
    S = a.scale
    a.rc *= S
    a.w *= S
    a.sr *= S
    a.dr0 *= S
    a.xi *= S
    a.drive = int(a.drive * S)
    a.fade = int(a.fade * S)
    a.T = int(a.T * S)
    a.every = int(a.every * S)
    a.N *= S * S
    t0 = time.time()
    x = np.arange(a.n) - a.n // 2 + 0.5
    X, Y = np.meshgrid(x, x, indexing="ij")
    R = np.hypot(X, Y)
    P = np.arctan2(Y, X)
    Ri = R.astype(int).ravel()
    cnt = np.maximum(np.bincount(Ri), 1)
    bg = a.K * 0.5 * (1 - np.tanh((R - a.rc) / a.w))
    a.trapR *= S
    trap = a.trapK * np.clip(1 - (R / a.trapR) ** 2, 0, None)
    kst = a.strapK * (a.cb / (a.xi)) ** 2 * (R / a.trapR) ** 2
    r0 = a.rc - a.dr0
    ells = [int(v) for v in a.ells.split(",")]
    M = len(ells)
    F = np.array(
        [np.exp(-0.5 * ((R - r0) / a.sr) ** 2) * np.exp(1j * l * P) for l in ells]
    )
    om = np.array(
        [a.omf * abs(l) * np.sqrt(0.5) / (np.sqrt(1 + a.K + a.y0) * a.rc) for l in ells]
    )[:, None, None]
    z = np.zeros_like(F)
    bE, bW, bN, bS, s = z.copy(), z.copy(), z.copy(), z.copy(), z.copy()
    sp = int(30 * S)
    edge = np.minimum.reduce([X - x.min(), x.max() - X, Y - x.min(), x.max() - Y])
    damp = (
        np.where(edge < sp, np.exp(-0.15 * ((sp - edge) / sp) ** 2), 1.0)
        if a.sponge
        else np.ones_like(R)
    )
    hold = R < a.rc + 15 * S
    u = np.zeros_like(R)
    pb = np.zeros_like(R)
    resid = 0.0
    kap = (a.cb / a.xi) ** 2
    ymin = 1e-3
    y = np.maximum(ymin, 4 * (bg + trap + a.y0))
    absorbed = 0.0
    wcore = 0.0
    print(
        f"ringq: 2D TLM, stub admittance y = 4(core + y0 {a.y0} + u), stub {'charge-conserving (y s kept when y changes)' if a.charge else 'voltage-held'}; "
        f"band u: m u_tt = m(cb^2 lap u - kappa u) + 4|s|^2 (m {a.m}, cb {a.cb}, xi {a.xi}); live {a.live}; ells {ells}; N {a.N}; core faded over {a.fade}",
        flush=True,
    )

    def ec():
        return (
            sum((abs(q) ** 2).sum() for q in (bE, bW, bN, bS))
            + (y * (abs(s) ** 2).sum(0)).sum()
        )

    def Ku(v):
        return a.m * ((kap + kst) * v - a.cb**2 * lap(v))

    def eb():
        return (0.5 * pb**2 / a.m + 0.5 * u * Ku(u)).sum()

    def yof(v, fb):
        return np.maximum(ymin, 4 * (fb * bg + trap + a.y0 + np.logaddexp(0, v)))

    Td = a.drive
    for t in range(-Td, a.T + 1):
        if t < 0:
            g = np.sin(np.pi * (t + Td) / Td) ** 2 * np.exp(-1j * om * t) * 0.05
            for q in (bE, bW, bN, bS):
                q += g * F
        if t == 0:
            tot = sum((abs(q) ** 2).sum(axis=(1, 2)) for q in (bE, bW, bN, bS)) + (
                y * abs(s) ** 2
            ).sum(axis=(1, 2))
            nrm = np.sqrt(a.N / M / tot)[:, None, None]
            bE, bW, bN, bS, s = (q * nrm for q in (bE, bW, bN, bS, s))
            E0 = ec() + eb()
        aW = np.roll(bE, 1, 1)
        aE = np.roll(bW, -1, 1)
        aS = np.roll(bN, 1, 2)
        aN = np.roll(bS, -1, 2)
        V = 2 * (aW + aE + aS + aN + y * s) / (4 + y)
        bE, bW, bN, bS, s = V - aE, V - aW, V - aN, V - aS, V - s
        fb = min(1.0, max(0.0, 1 - t / a.fade)) if (a.fade > 0 and t >= 0) else 1.0
        y1 = np.maximum(ymin, 4 * (fb * bg + trap + a.y0 + np.logaddexp(0, u)))
        if a.charge:
            st = (y * (abs(s) ** 2).sum(0)).sum()
            s = s * (y / y1)
            if t >= 0:
                wcore += (y1 * (abs(s) ** 2).sum(0)).sum() - st
        y = y1
        if a.live and t >= 0:
            Q2 = (abs(y * s) ** 2).sum(0)
            Vf = lambda v: Q2 / yof(v, fb)
            V0 = Vf(u)
            dV0 = -Q2 * 4 / (1 + np.exp(-u)) / y**2
            un = u + pb / a.m
            for it in range(60):
                dv = un - u
                small = np.abs(dv) < 1e-9
                dg = np.where(small, dV0, (Vf(un) - V0) / np.where(small, 1.0, dv))
                pn = pb - Ku(0.5 * (u + un)) - dg
                un_new = u + 0.5 * (pb + pn) / a.m
                err = np.abs(un_new - un).max()
                un = un_new
                if err < 1e-12:
                    break
            resid = max(resid, err)
            yn = yof(un, fb)
            s = s * (y / yn)
            y = yn
            u, pb = un, pn
            if a.bsponge:
                eb0 = eb()
                u *= damp
                pb *= damp
                absorbed += eb0 - eb()
        if t >= 0:
            e_before = sum((abs(q) ** 2).sum() for q in (bE, bW, bN, bS))
            for q in (bE, bW, bN, bS):
                q *= damp
            absorbed += e_before - sum((abs(q) ** 2).sum() for q in (bE, bW, bN, bS))
        if t >= 0 and t % a.every == 0:
            inc = sum(abs(q) ** 2 for q in (aW, aE, aS, aN)) + y * abs(s) ** 2
            e = inc.sum(0)
            hm = [inc[i][hold].sum() / (a.N / M) for i in range(M)]
            er = np.bincount(Ri, weights=e.ravel())
            rp = np.argmax(er / cnt)
            ring = np.abs(R - rp) < 2
            cE, bEn = ec(), eb()
            print(
                f"  t {t:6d}: core {fb:.2f} | content {cE / a.N:.4f} held {e[hold].sum() / a.N:.4f} per comp {' '.join(f'{v:.3f}' for v in hm)} | ring r {rp:3d} azim sd/mean {e[ring].std() / max(e[ring].mean(), 1e-300):.2f} | "
                f"u max {u.max():6.2f} min {u.min():6.2f} y min {y.min():.3g} at r {np.argmax(np.bincount(Ri, weights=u.ravel()) / cnt):3d} | band {bEn / a.N:+.4f} | absorbed {absorbed / a.N:.4f} | core work {wcore / a.N:+.4f} | total-E0-work {(cE + bEn + absorbed - wcore - E0) / a.N:+.2e} | solver resid {resid:.1e} | {time.time() - t0:.0f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
