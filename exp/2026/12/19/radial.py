import sys

import numpy as np


def wrap(d, L):
    return d - L * np.round(d / L)


def profile(path):
    z = np.load(path)
    Y, T, es, Mf, L = z["Y"], z["T"], z["es"], z["Mf"], float(z["L"])
    ctr = np.array([float(z["xc"]), float(z["c"]), float(z["c"])])
    base = Y[T[:, 0]]
    cen = base + sum(wrap(Y[T[:, j]] - base, L) for j in range(4)) / 4
    rt = np.linalg.norm(wrap(cen - ctr, L), axis=1)
    rp = np.linalg.norm(wrap(Y - ctr, L), axis=1)
    edges = np.arange(0, L / 2, 1.0)
    print(
        f"== {path}: kappa {float(z['kappa'])} speed {float(z['vel'])}; total volume change {es.sum():+.3e}, total time cost {(Mf - 1).sum():+.3e}"
    )
    print(
        "   r    | shell mean vol chg | cumulative vol chg | shell mean time cost | cumulative time cost"
    )
    cv = ct = 0.0
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mt = (rt >= lo) & (rt < hi)
        mp = (rp >= lo) & (rp < hi)
        cv += es[mt].sum()
        ct += (Mf[mp] - 1).sum()
        sv = es[mt].mean() if mt.any() else 0.0
        st = (Mf[mp] - 1).mean() if mp.any() else 0.0
        rows.append((hi, sv, cv, st, ct))
        print(
            f"  {lo:4.0f}-{hi:<3.0f}| {sv:+.3e}          | {cv:+.3e}          | {st:+.3e}            | {ct:+.3e}"
        )
    r = np.array([x[0] for x in rows]) - 0.5
    cum = np.array([x[2] for x in rows])
    shell = np.array([x[1] for x in rows])
    cross = [
        r[i]
        for i in range(1, len(cum))
        if cum[i - 1] < 0 <= cum[i] or cum[i - 1] > 0 >= cum[i]
    ]
    print(
        f"  cumulative volume change returns through zero at r = {', '.join(f'{x:.1f}' for x in cross) or 'never'}"
    )
    for lo, hi in [(2, 5), (5, 10), (10, 20)]:
        m = (r >= lo) & (r < hi) & (np.abs(shell) > 0)
        if m.sum() > 2:
            s = np.polyfit(np.log(r[m]), np.log(np.abs(shell[m])), 1)[0]
            print(
                f"  |shell mean volume change| falloff exponent r {lo}-{hi}: {s:+.2f}"
            )


for p in sys.argv[1:]:
    profile(p)
