import argparse
from multiprocessing import Pool

import numpy as np
from wkb import family, mode

RC = 40.0


def job(args):
    fam, K, sh, ell = args
    w, p = (sh * RC, 2.0) if fam in ("tanh", "ramp") else (4.0, sh)
    try:
        res = mode(family(fam, K, RC, w, p, 0.0), ell, 25 * RC, N=12000)
    except Exception:
        res = None
    if res is None:
        return (fam, K, sh, ell, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)
    try:
        r1 = mode(family(fam, K, RC, w, p, 0.0), ell, 25 * RC, nr=1, N=12000)
    except Exception:
        r1 = None
    o1, g1 = (r1["om"] / res["om"], r1["gam"] / r1["om"]) if r1 else (np.nan, np.nan)
    return (
        fam,
        K,
        sh,
        ell,
        res["om"] * RC,
        res["om"] * res["rms"],
        res["gam"] / res["om"],
        res["nedge"],
        o1,
        g1,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--lo", type=float, default=2.6)
    ap.add_argument("--hi", type=float, default=4.0)
    ap.add_argument("--Ks", default="0.5,1,2,4,8,16,32")
    ap.add_argument("--ells", default="2,3,4,6,8,12,16,24,32,48,64")
    ap.add_argument("--out", default="scan.npy")
    a = ap.parse_args()
    Ks = [float(x) for x in a.Ks.split(",")]
    shapes = {
        "tanh": [0.0125, 0.025, 0.05, 0.1, 0.2],
        "ramp": [0.025, 0.05, 0.1, 0.2],
        "pow": [2, 3, 4, 6, 8, 12, 16],
        "gauss": [2, 3, 4, 6, 8, 12, 16],
    }
    ells = [int(x) for x in a.ells.split(",")]
    tasks = [
        (f, K, sh, l) for f in shapes for K in Ks for sh in shapes[f] for l in ells
    ]
    with Pool(a.procs) as pool:
        out = pool.map(job, tasks, chunksize=4)
    np.save(a.out, np.array(out, dtype=object), allow_pickle=True)
    print(f"{len(out)} cases; trapped {sum(1 for o in out if np.isfinite(o[6]))}")
    print(
        f"omega*rms in [{a.lo}, {a.hi}]; overtone ratio target 1.535 (Roper / N), overtone gamma/omega ~0.24, ground locked"
    )
    c = [o for o in out if np.isfinite(o[6]) and a.lo <= o[5] <= a.hi]
    print(
        f"{len(c)} in radius band; with an overtone below the barrier top: {sum(np.isfinite(o[8]) and o[8] > 1.01 for o in c)}; max overtone ratio {max([o[8] for o in c if np.isfinite(o[8])] or [np.nan]):.3f}"
    )

    def score(o):
        if not np.isfinite(o[8]) or o[8] < 1.01:
            return 1e9
        return abs(np.log(o[8] / 1.535)) + 0.3 * abs(np.log10(max(o[9], 1e-300) / 0.24))

    for o in sorted(c, key=score)[:20]:
        print(
            f"  {o[0]:5s} {o[2]:6} K {o[1]:5} ell {o[3]:3d} n_edge {o[7]:6.2f} omega*rms {o[5]:.2f} ground g/w {o[6]:.1e} | overtone ratio {o[8]:.3f} g/w {o[9]:.1e}"
        )
    print("radius band, no overtone trapped (ground only):")
    for o in [o for o in c if not np.isfinite(o[8])][:15]:
        print(
            f"  {o[0]:5s} {o[2]:6} K {o[1]:5} ell {o[3]:3d} n_edge {o[7]:6.2f} omega*rms {o[5]:.2f} ground g/w {o[6]:.1e}"
        )


if __name__ == "__main__":
    main()
