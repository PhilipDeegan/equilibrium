import argparse

import numpy as np
import zoom


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=int, default=5)
    ap.add_argument("--nwin", type=int, default=24)
    ap.add_argument("--A", type=float, default=1e3)
    a = ap.parse_args()
    rows = []
    for w in range(a.nwin):
        s = w / a.nwin
        L0 = zoom.level0(24, 0.5, "crest", 3)
        k, om, xs = L0.k, L0.w, L0.xs
        L0.f = lambda th, s=s: np.cos(th + 2 * np.pi * s)
        f = L0.f
        tE, tB = L0.tE, L0.tB
        L0.E = np.array([f(k * (L0.xn - xs) - om * t) for t in tE])
        L0.B = np.array([-f(k * (L0.xb - xs) - om * t) for t in tB])
        P = L0
        for lv in range(1, a.levels + 1):
            C = zoom.run_child(P, 27, 3**lv, None)
            P, C = C, None
        C = P
        q = 1.0 / a.A
        lam = C.dt / C.h
        nE = np.round(C.E[0] / q).astype(np.int64)
        nB = np.round(C.B[0] / q).astype(np.int64)
        rE, rB = np.zeros(len(nE)), np.zeros(len(nB))
        H = [nE.copy()]
        for n in range(len(C.B)):
            rE[1:-1] += lam * (nB[1:] - nB[:-1])
            d = np.round(rE[1:-1]).astype(np.int64)
            rE[1:-1] -= d
            nE = nE.copy()
            nE[1:-1] += d
            nE[[0, -1]] = np.round(C.E[n + 1, [0, -1]] / q).astype(np.int64)
            rB += lam * (nE[1:] - nE[:-1])
            db = np.round(rB).astype(np.int64)
            rB -= db
            nB = nB + db
            H.append(nE.copy())
        H = np.array(H)[:, 1:-1]
        Ec = C.E[:, 1:-1] / q
        rows.append(
            (
                s,
                Ec.mean(),
                H.mean(),
                Ec[-1].mean() - Ec[0].mean(),
                H[-1].mean() - H[0].mean(),
                np.abs(np.diff(H, axis=0)).sum(1).mean(),
                H.std(1).mean(),
            )
        )
    R = np.array(rows)
    print(
        f"zoom-window sweep: {a.nwin} windows across one wavelength, level {a.levels} (window {27 / 24 / 3 ** a.levels:.2e} wavelengths, "
        f"{3 ** a.levels} ticks = one coarse tick), carry rule, amplitude {a.A:.0e} counts",
        flush=True,
    )
    print(
        "  position | field mean: continuum / counts | change over the coarse tick: continuum / counts | switches per tick | spread within window",
        flush=True,
    )
    for r in R:
        print(
            f"  {r[0]:.4f} | {r[1]:9.2f} / {r[2]:9.2f} | {r[3]:+8.3f} / {r[4]:+8.3f} | {r[5]:6.2f} | {r[6]:6.2f}",
            flush=True,
        )
    c1 = np.corrcoef(R[:, 1], R[:, 2])[0, 1]
    c2 = np.corrcoef(R[:, 3], R[:, 4])[0, 1]
    print(
        f"  across windows: counts vs continuum, field mean corr {c1:.6f} (max diff {np.abs(R[:, 1] - R[:, 2]).max():.2f} counts), "
        f"change corr {c2:.4f} (max diff {np.abs(R[:, 3] - R[:, 4]).max():.2f} counts); switching per tick vs |change|: corr "
        f"{np.corrcoef(R[:, 5], np.abs(R[:, 3]))[0, 1]:+.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
