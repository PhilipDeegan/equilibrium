import argparse
import time

import numba as nb
import numpy as np


def bcc(n):
    idx = np.arange(2 * n**3)
    sub, c = idx // n**3, idx % n**3
    x, y, z = c // (n * n), (c // n) % n, c % n
    nbr = np.zeros((len(idx), 8), np.int64)
    k = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                if True:
                    sx = np.where(sub == 0, -dx, dx)
                    sy = np.where(sub == 0, -dy, dy)
                    sz = np.where(sub == 0, -dz, dz)
                    j = (((x + sx) % n) * n + (y + sy) % n) * n + (z + sz) % n
                    nbr[:, k] = np.where(sub == 0, j + n**3, j)
                    k += 1
    return nbr


@nb.njit(cache=True)
def sweep(nbr, f, J, s, hs, up):
    N = len(s)
    M = np.zeros(len(hs))
    sizes = np.zeros(N + 1, np.int64)
    stack = np.zeros(N, np.int64)
    target = 1 if up else -1
    for ih in range(len(hs)):
        h = hs[ih]
        top = 0
        for i in range(N):
            if s[i] != target:
                loc = f[i] + h
                for m in range(8):
                    loc += J * s[nbr[i, m]]
                if loc * target > 0:
                    stack[top] = i
                    top += 1
        while top > 0:
            top -= 1
            seed = stack[top]
            if s[seed] == target:
                continue
            loc = f[seed] + h
            for m in range(8):
                loc += J * s[nbr[seed, m]]
            if loc * target <= 0:
                continue
            size = 0
            q = np.zeros(N, np.int64)
            qh = 0
            qt = 0
            q[qt] = seed
            qt += 1
            s[seed] = target
            size += 1
            while qh < qt:
                i = q[qh]
                qh += 1
                for m in range(8):
                    j = nbr[i, m]
                    if s[j] != target:
                        lj = f[j] + h
                        for m2 in range(8):
                            lj += J * s[nbr[j, m2]]
                        if lj * target > 0:
                            s[j] = target
                            size += 1
                            q[qt] = j
                            qt += 1
            sizes[size] += 1
        M[ih] = s.sum() / N
    return M, sizes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--R", type=float, default=2.0)
    ap.add_argument("--J", type=float, default=1.0)
    ap.add_argument("--dh", type=float, default=0.01)
    ap.add_argument("--hmax", type=float, default=12.0)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    t0 = time.time()
    nbr = bcc(a.n)
    N = len(nbr)
    f = np.random.default_rng(a.seed).normal(0, a.R, N)
    s = -np.ones(N, np.int64)
    hs = np.arange(-a.hmax, a.hmax + a.dh / 2, a.dh)
    Mup, szu = sweep(nbr, f, a.J, s, hs, True)
    Mdn, szd = sweep(nbr, f, a.J, s, hs[::-1], False)
    hc_up = hs[np.argmax(Mup > 0)]
    hc_dn = hs[::-1][np.argmax(Mdn < 0)]
    sz = szu + szd
    big = np.nonzero(sz)[0].max()
    edges = np.unique(np.round(np.logspace(0, np.log10(N), 12)).astype(int))
    hist = [sz[edges[i] : edges[i + 1]].sum() for i in range(len(edges) - 1)]
    jump = np.abs(np.diff(Mup)).max()
    print(
        f"domains: BCC {a.n}^3 x2 = {N} sites (8 nbrs), alignment J {a.J}, random local preference sd R {a.R} (seed {a.seed}), bias ramp "
        f"+-{a.hmax} step {a.dh} | {time.time() - t0:.0f}s"
    )
    print(
        f"  coercive bias: up {hc_up:+.2f}, down {hc_dn:+.2f} (loop width {hc_up - hc_dn:.2f}); largest single jump in M {jump:.3f}; "
        f"largest avalanche {big} sites ({big / N:.3f} of all); avalanches {sz.sum()}"
    )
    print(
        "  avalanche sizes (counts in log bins "
        + " ".join(f"{edges[i]}-{edges[i + 1] - 1}" for i in range(len(hist)))
        + "): "
        + " ".join(str(x) for x in hist)
    )
    print(
        "  M along the up ramp at bias -4..4: "
        + " ".join(
            f"{Mup[np.argmin(np.abs(hs - h))]:+.2f}" for h in np.arange(-4, 4.1, 1)
        )
    )


if __name__ == "__main__":
    main()
