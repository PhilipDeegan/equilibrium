import argparse
import copy
import time

import numpy as np

from lg import LG, start


def make(n, fill, settle, seed):
    g = LG(n, 6, swap2=True)
    g.smask = np.arange(14) >= 8
    g.tables()
    start(g, "rest_random", int(fill * 2 * n**3), np.random.default_rng(seed))
    for _ in range(settle):
        g.step()
    return g


def density(g):
    return [g.r[k] - g.floor + g.m[k].sum(0) for k in (0, 1)]


def flow(g):
    return [
        np.tensordot(g.v[k].T, g.m[k].astype(np.int64), axes=(1, 0)) for k in (0, 1)
    ]


def block(f, L):
    n = f[0].shape[-1]
    b = n // L
    s = f[0] + f[1]
    s = s[..., : b * L, : b * L, : b * L]
    sh = s.shape[:-3] + (b, L, b, L, b, L)
    return s.reshape(sh).sum(axis=(-5, -3, -1))


def lap(x):
    return sum(np.roll(x, 1, a) + np.roll(x, -1, a) for a in (-3, -2, -1)) - 6 * x


def coarse(a):
    g = make(a.n, a.fill, a.settle, 5)
    Ls = [L for L in (1, 3, 9, 27) if a.n // L >= 3]
    lags = sorted({1, 3, 9, 27} | set(Ls))
    snaps = {0: (density(g), flow(g))}
    for s in range(1, max(lags) + 1):
        g.step()
        if s in lags:
            snaps[s] = (density(g), flow(g))
    print(
        f"coarse ladder: lattice gas n {a.n}, fill {a.fill}, square splash 6, settled {a.settle}; blocks of L^3 cells (2 L^3 sites)",
        flush=True,
    )
    for L in Ls:
        E0 = block(snaps[0][0], L).astype(float)
        sites = 2 * L**3
        mu = E0.mean() / sites
        var = E0.var() / sites
        nb = np.mean(
            [
                np.corrcoef(E0.ravel(), np.roll(E0, 1, ax).ravel())[0, 1]
                for ax in range(3)
            ]
        )
        J0 = block(snaps[0][1], L).astype(float)
        jv = (J0**2).mean() / sites / 3
        out = [
            f"L {L:2d}: mean {mu:.3f}, variance per site {var:.3f}, neighbour corr {nb:+.3f}, flow variance per site {jv:.3f}"
        ]
        for lag in (L, 3 * L) if 3 * L in snaps else (L,):
            E1 = block(snaps[lag][0], L).astype(float)
            dE = E1 - E0
            lp = lap(E0)
            D = float((dE * lp).sum() / (lp * lp).sum()) if (lp * lp).sum() else 0.0
            ac = float(np.corrcoef(E0.ravel(), E1.ravel())[0, 1])
            out.append(
                f"lag {lag}: autocorr {ac:+.3f}, response to block Laplacian {D:+.4f} (x L^2/lag {D * L * L / lag:+.3f})"
            )
        print("  " + "; ".join(out), flush=True)


def feature(a):
    g = make(a.n, a.fill, a.settle, 5)
    n, c = a.n, a.n // 2
    P = [
        np.indices((n,) * 3).transpose(1, 2, 3, 0).astype(float) + h for h in (0.0, 0.5)
    ]
    rr = [np.linalg.norm(((p - c) + n / 2) % n - n / 2, axis=-1) for p in P]
    h = copy.deepcopy(g)
    R = a.w / 2
    added = 0
    for k in (0, 1):
        m = rr[k] <= R
        h.r[k][m] += a.amp
        added += int(m.sum()) * a.amp
    r2 = lambda f: sum(float((f[k] * rr[k] ** 2).sum()) for k in (0, 1))
    tot = lambda f: sum(int(f[k].sum()) for k in (0, 1))
    d0 = [density(h)[k] - density(g)[k] for k in (0, 1)]
    m0 = r2(d0) / added
    print(
        f"feature ladder: bump of +{a.amp} per site within radius {R} (w {a.w}, {added} counts) in equilibrium fill {a.fill}, n {a.n}; "
        f"twin without the bump; <r^2> of the excess (start {m0:.2f})",
        flush=True,
    )
    t0 = time.time()
    for s in range(1, a.steps + 1):
        g.step()
        h.step()
        if s in a.report:
            d = [density(h)[k] - density(g)[k] for k in (0, 1)]
            m2 = r2(d) / tot(d)
            noise = sum(int(np.abs(d[k]).sum()) for k in (0, 1)) / added
            print(
                f"  t {s:4d} (t/w {s / a.w:6.2f}, t/w^2 {s / a.w**2:7.3f}): excess conserved {tot(d) == added}, <r^2>-start {m2 - m0:9.1f}, "
                f"/w^2 {(m2 - m0) / a.w**2:7.3f}, /t {(m2 - m0) / s:6.2f}, /t^2 {(m2 - m0) / s**2:6.3f}, |diff|/added {noise:5.2f} | {time.time() - t0:.0f}s",
                flush=True,
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode")
    ap.add_argument("--n", type=int, default=81)
    ap.add_argument("--fill", type=float, default=4)
    ap.add_argument("--settle", type=int, default=400)
    ap.add_argument("--w", type=int, default=9)
    ap.add_argument("--amp", type=int, default=2)
    ap.add_argument("--steps", type=int, default=400)
    a = ap.parse_args()
    a.report = sorted(
        {x for x in (1, 2, 4, 8, 16, 32, 64, 128, 256, 400, 800) if x <= a.steps}
    )
    {"coarse": coarse, "feature": feature}[a.mode](a)


if __name__ == "__main__":
    main()
