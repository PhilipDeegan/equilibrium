import argparse
from multiprocessing import Pool

import numpy as np
from ladder import ladder

RC = 40.0


def job(t):
    fam, K, sh, ell = t
    w, p = (sh * RC, 2.0) if fam in ("tanh", "ramp") else (4.0, sh)
    try:
        L = ladder(fam, K, RC, w, p, 0.0, ell, dr=0.2)
    except Exception:
        L = []
    if not L:
        return (fam, K, sh, ell, 0, np.nan, np.nan, np.nan, np.nan, np.nan)
    g = L[0]
    rat = [x["om"] / g["om"] for x in L]
    j = int(np.argmin([abs(np.log(q / 1.535)) for q in rat])) if len(L) > 1 else None
    return (
        fam,
        K,
        sh,
        ell,
        len(L),
        g["om"] * g["rms"],
        g["gam"] / g["om"],
        rat[j] if j else np.nan,
        L[j]["gam"] / L[j]["om"] if j else np.nan,
        L[1]["gam"] / L[1]["om"] if len(L) > 1 else np.nan,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--Ks", default="1,1.5,2,3,4,6,8")
    ap.add_argument("--ells", default="3,4,5,6,8,10,12,16")
    a = ap.parse_args()
    shapes = {
        "tanh": [0.0125, 0.025, 0.05, 0.1, 0.2],
        "ramp": [0.025, 0.1, 0.2],
        "pow": [2, 3, 4, 8, 16],
        "gauss": [2, 3, 4, 8, 16],
    }
    tasks = [
        (f, float(K), sh, int(l))
        for f in shapes
        for K in a.Ks.split(",")
        for sh in shapes[f]
        for l in a.ells.split(",")
    ]
    with Pool(a.procs) as pool:
        out = pool.map(job, tasks, chunksize=2)
    np.save("scan2.npy", np.array(out, dtype=object), allow_pickle=True)
    c = [o for o in out if o[4] and 2.6 <= o[5] <= 4.0]
    print(
        f"{len(out)} cases, {sum(1 for o in out if o[4])} trap, {len(c)} with ground omega*rms in [2.6, 4.0]"
    )
    print(
        "ground leak/period bin -> best state near x1.535: (ratio, its leak/period), and # trapped states"
    )
    for lo, hi in [(0, 1e-12), (1e-12, 1e-8), (1e-8, 1e-5), (1e-5, 1e-2), (1e-2, 1)]:
        s = [
            o
            for o in c
            if lo <= o[6] < hi and np.isfinite(o[7]) and abs(np.log(o[7] / 1.535)) < 0.1
        ]
        if s:
            b = max(s, key=lambda o: o[8])
            print(
                f"  {lo:.0e}-{hi:.0e}: {len(s)} near 1.535; leakiest such state g/w {b[8]:.1e} ({b[0]} {b[2]} K {b[1]} ell {b[3]}, ratio {b[7]:.3f}, ground {b[6]:.1e}, {b[4]} states)"
            )
        else:
            print(f"  {lo:.0e}-{hi:.0e}: none near 1.535")
    print("leak growth per state (1st excited / ground), radius band:")
    q = [o[9] / o[6] for o in c if np.isfinite(o[9]) and o[6] > 0]
    print(f"  median {np.median(q):.1e}, max {np.max(q):.1e}")


if __name__ == "__main__":
    main()
