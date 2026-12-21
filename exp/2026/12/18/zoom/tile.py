import argparse

import numpy as np


def exact(xn, xb, t_e, t_b, k, w, s):
    E = np.array([np.cos(k * xn - w * t + 2 * np.pi * s) for t in t_e])
    B = np.array([-np.cos(k * xb - w * t + 2 * np.pi * s) for t in t_b])
    return E, B


def cont_run(E0, B0, endsE, lam):
    N = len(endsE) - 1
    E = np.zeros((N + 1, len(E0)))
    E[0] = E0
    b = B0.copy()
    for n in range(N):
        e = E[n].copy()
        e[1:-1] += lam * (b[1:] - b[:-1])
        e[[0, -1]] = endsE[n + 1]
        E[n + 1] = e
        b = b + lam * (e[1:] - e[:-1])
    return E


def count_run(nE0, nB0, endsN, lam):
    N = len(endsN) - 1
    nE, nB = nE0.copy(), nB0.copy()
    rE, rB = np.zeros(len(nE)), np.zeros(len(nB))
    H = np.zeros((N + 1, len(nE)), np.int64)
    H[0] = nE
    for n in range(N):
        rE[1:-1] += lam * (nB[1:] - nB[:-1])
        d = np.round(rE[1:-1]).astype(np.int64)
        rE[1:-1] -= d
        nE = nE.copy()
        nE[1:-1] += d
        nE[[0, -1]] = endsN[n + 1]
        rB += lam * (nE[1:] - nE[:-1])
        db = np.round(rB).astype(np.int64)
        rB -= db
        nB = nB + db
        H[n + 1] = nE
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, default=4)
    ap.add_argument("--tiles", type=int, default=9)
    ap.add_argument("--cells", type=int, default=27)
    ap.add_argument("--A", type=float, default=1e3)
    ap.add_argument("--s", type=float, default=0.25)
    ap.add_argument("--passes", type=int, default=14)
    a = ap.parse_args()
    n0, nu = 24, 0.5
    h = 1.0 / n0 / 3**a.level
    dt = nu * h
    k = 2 * np.pi
    w0 = 2 / (nu / n0) * np.arcsin(nu * np.sin(k / n0 / 2))
    N = 3**a.level
    M = a.tiles * a.cells
    xn = (np.arange(M + 1) - M / 2) * h
    xb = xn[:-1] + h / 2
    tE = np.arange(N + 1) * dt
    tB = (np.arange(N) + 0.5) * dt
    Ex, Bx = exact(xn, xb, tE, tB, k, w0, a.s)
    lam = nu
    Ec = cont_run(Ex[0], Bx[0], Ex[:, [0, -1]], lam)
    q = 1.0 / a.A
    nE0 = np.round(Ex[0] / q).astype(np.int64)
    nB0 = np.round(Bx[0] / q).astype(np.int64)
    ends = np.round(Ex[:, [0, -1]] / q).astype(np.int64)
    G = count_run(nE0, nB0, ends, lam)
    Ac = Ec / q
    print(
        f"tile: stretch of {a.tiles} tiles x {a.cells} cells at zoom level {a.level} (cell {h:.2e} wavelengths, stretch {M * h:.3e} wavelengths, "
        f"{N} ticks = one coarse tick), window position {a.s} of a wavelength; amplitude {a.A:.0e} counts; carry rule; outer ends driven "
        f"by the coarse wave (rounded); continuum on the stretch matches the coarse wave to {np.abs(Ec - Ex).max() / q:.2e} counts",
        flush=True,
    )
    print(
        f"  whole stretch in one piece: error vs continuum rms {np.sqrt(((G - Ac)[:, 1:-1] ** 2).mean()):.3f} counts, 27-block "
        f"{np.sqrt(((G.reshape(N + 1, -1)[:, :M].reshape(N + 1, a.tiles, a.cells).mean(2) - Ac[:, :M].reshape(N + 1, a.tiles, a.cells).mean(2)) ** 2).mean()):.3f}",
        flush=True,
    )
    lo = [max(0, i * a.cells - 1) for i in range(a.tiles)]
    hi = [min(M, (i + 1) * a.cells + 1) for i in range(a.tiles)]
    hist = [np.tile(nE0[[l, r]], (N + 1, 1)) for l, r in zip(lo, hi)]
    for i in (0,):
        hist[0][:, 0] = ends[:, 0]
    hist[-1][:, 1] = ends[:, 1]
    tiles_H = [None] * a.tiles
    for p in range(1, a.passes + 1):
        for i in range(a.tiles):
            tiles_H[i] = count_run(
                nE0[lo[i] : hi[i] + 1], nB0[lo[i] : hi[i]], hist[i], lam
            )
        mism = 0
        for i in range(a.tiles - 1):
            jL = np.arange(hi[i] - 1, hi[i] + 0)
            a_ = tiles_H[i][:, (jL - lo[i])]
            b_ = tiles_H[i + 1][:, (jL - lo[i + 1])]
            mism = max(mism, int(np.abs(a_ - b_).max()))
        S = np.zeros((N + 1, M + 1))
        for i in range(a.tiles):
            l0 = i * a.cells
            S[:, l0 : l0 + a.cells + 1] = tiles_H[i][
                :, l0 - lo[i] : l0 - lo[i] + a.cells + 1
            ]
        err = S - Ac
        blk = np.sqrt(
            (
                (
                    S[:, :M].reshape(N + 1, a.tiles, a.cells).mean(2)
                    - Ac[:, :M].reshape(N + 1, a.tiles, a.cells).mean(2)
                )
                ** 2
            ).mean()
        )
        jn = [i * a.cells for i in range(1, a.tiles)]
        jump_join = np.abs(np.diff(S, axis=1))[:, [j - 1 for j in jn] + jn].mean()
        jump_in = np.abs(np.diff(S, axis=1)).mean()
        dg = np.abs(S - G).max()
        print(
            f"  pass {p:2d}: join mismatch (two copies of the overlap cells) max {mism} counts | stitched error rms {np.sqrt((err[:, 1:-1] ** 2).mean()):.3f}, "
            f"27-block {blk:.3f} | step between neighbours at joins {jump_join:.3f} vs everywhere {jump_in:.3f} | max diff from one-piece {dg:.0f}",
            flush=True,
        )
        for i in range(a.tiles):
            if i > 0:
                hist[i][:, 0] = tiles_H[i - 1][:, lo[i] - lo[i - 1]]
            if i < a.tiles - 1:
                hist[i][:, 1] = tiles_H[i + 1][:, hi[i] - lo[i + 1]]


if __name__ == "__main__":
    main()
