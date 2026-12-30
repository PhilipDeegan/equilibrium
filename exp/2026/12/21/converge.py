import argparse
import time

import numpy as np
from sitevec import KV, LINKS, POLS, W, klaunch, shift


def run_case(r, f, rf, pol, Qd0, free=None, ampf=1.0):
    lam, sig = 16.0 * r, 32.0 * r
    nx = 640 * r
    x0 = float(nx)
    steps = 1200 * r
    X = [2 * np.arange(nx) + s for s in range(2)]
    amp = ampf * 1.3e5 * lam / 32
    prof = (
        lambda xx: amp
        * np.exp(-((xx - x0) ** 2) / (2 * sig**2))
        * np.cos(2 * np.pi * (xx - x0) / lam)
    )
    L = 1e18 if f is None else f
    P = KV((nx, 1, 1), L, Qd0 * r * r, rf)
    klaunch(P, prof, pol, 1.0)
    B0 = P.books()
    for _ in range(steps):
        P.step()
    d = [(W * P.p[s].astype(float) ** 2).sum(axis=(0, 2, 3)) for s in range(2)]
    cut = 212 * r
    er = sum(d[s][X[s] > x0 + cut].sum() for s in range(2))
    el = sum(d[s][X[s] < x0 - cut].sum() for s in range(2))
    mid = sum(d[s][np.abs(X[s] - x0) <= cut].sum() for s in range(2))
    return P, B0, er, el, mid


def peak(r, ampf=1.0):
    lam, nx = 16.0 * r, 640 * r
    x0 = float(nx)
    amp = ampf * 1.3e5 * lam / 32
    P = KV((nx, 1, 1), 1e18, 10**9, 0.0)
    klaunch(
        P,
        lambda xx: amp
        * np.exp(-((xx - x0) ** 2) / (2 * (32.0 * r) ** 2))
        * np.cos(2 * np.pi * (xx - x0) / lam),
        POLS["y"],
        1.0,
    )
    best = 0.0
    for _ in range(100 * r):
        P.step()
        q = [W * P.p[s].astype(float) ** 2 for s in range(2)]
        for s in range(2):
            m2 = q[s].sum(axis=0)
            for i in range(7):
                m2 = m2 + shift([q[0][i], q[1][i]], s, -LINKS[i])
            best = max(best, float(np.sqrt(m2 / 32).max()))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r", type=int, default=1)
    ap.add_argument("--fs", default="0.8,0.4")
    ap.add_argument("--rf", type=float, default=0.5)
    ap.add_argument("--Qd0", type=float, default=3.2e8 / 4)
    ap.add_argument("--pols", default="y,yz")
    ap.add_argument("--ampf", type=float, default=1.0)
    ap.add_argument("--rs", default="")
    a = ap.parse_args()
    t0 = time.time()
    for r in ([int(v) for v in a.rs.split(",")] if a.rs else [a.r]):
        one(a, r, t0)


def one(a, r, t0):
    Qd0 = a.Qd0 * a.ampf
    pk = peak(r, a.ampf)
    free = {}
    for pn in a.pols.split(","):
        _, _, er, el, mid = run_case(r, None, 0.0, POLS[pn], Qd0, ampf=a.ampf)
        free[pn] = (er, el)
    print(
        f"converge r {r}: lam {16 * r} sig {32 * r} box {1280 * r} (x units) steps {1200 * r} Qd {Qd0 * r * r:.2e} ampf {a.ampf} "
        f"(x4 per doubling), site peak {pk:.0f}, rest rf {a.rf}; light out = energy beyond +-{212 * r} from the start "
        f"(free run's packet fully there, no wrap); free setup {time.time() - t0:.0f}s",
        flush=True,
    )
    for f in [float(v) for v in a.fs.split(",")]:
        for pn in a.pols.split(","):
            t1 = time.time()
            P, B0, er, el, mid = run_case(r, f * pk, a.rf, POLS[pn], Qd0, ampf=a.ampf)
            sites = 2 * 640 * r
            print(
                f"  r {r} f {f:g} pol {pn}: light out {er / free[pn][0]:.4f} / {el / free[pn][1]:.4f}; current "
                f"{P.kinetic() / B0:.4f} rest {P.rest / B0:.4f} field left in the middle {mid / B0:.4f}; books "
                f"{P.books() / B0:.6f} lost {P.lost / B0:.1e}; pairs {P.created:.4e} (per unit length {P.created / r:.4e}), "
                f"max per site {max(int(P.ns[s].max()) for s in range(2)):.3e}; {time.time() - t1:.0f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
