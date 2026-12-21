import argparse

import numpy as np
from qnm import resonances
from wkb import family


def ladder(fam, K, rc, w, p, m, ell, R0=None, dr=0.1):
    n = family(fam, K, rc, w, p, m)
    R0 = R0 or max(4 * rc, 150.0)
    rr = np.linspace(1, 3 * rc, 6000)
    nr = n(rr) * rr
    top = (
        ell / nr.min()
        if False
        else ell / (nr[np.argmax(np.diff(nr) < 0)] if (np.diff(nr) < 0).any() else rc)
    )
    seen = []
    for t in np.linspace(0.3, 2.5, 12) * top:
        try:
            res = resonances(n, ell, R0, R0 + 100, dr, target=t, k=10)
        except Exception:
            continue
        for x in res:
            if x["rms"] < 1.5 * rc and x["gam"] / x["om"] < 0.6 and x["gam"] > -1e-9:
                if not any(abs(x["om"] - s["om"]) < 1e-4 * x["om"] for s in seen):
                    seen.append(x)
    return sorted(seen, key=lambda x: x["om"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fam", default="tanh")
    ap.add_argument("--K", type=float, default=1.0)
    ap.add_argument("--rc", type=float, default=40.0)
    ap.add_argument("--w", type=float, default=4.0)
    ap.add_argument("--p", type=float, default=2.0)
    ap.add_argument("--m", type=float, default=0.0)
    ap.add_argument("--ells", default="12")
    a = ap.parse_args()
    for ell in map(int, a.ells.split(",")):
        L = ladder(a.fam, a.K, a.rc, a.w, a.p, a.m, ell)
        print(f"{a.fam} K {a.K} w {a.w} p {a.p} ell {ell}: {len(L)} trapped")
        for x in L:
            print(
                f"   omega {x['om']:.4f} (x{x['om'] / L[0]['om']:.3f}) g/w {x['gam'] / x['om']:.2e} omega*rms {x['om'] * x['rms']:.2f}"
            )


if __name__ == "__main__":
    main()
