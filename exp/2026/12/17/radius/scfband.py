import argparse
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

sys.path.insert(0, "../scan")
from qnm import resonances


def screened(f, r, dr, xi):
    N = len(r)
    rp = r + dr / 2
    rm = r - dr / 2
    main = 1 + xi**2 * (rp + rm) / (r * dr**2)
    up = -(xi**2) * rp[:-1] / (r[:-1] * dr**2)
    lo = -(xi**2) * rm[1:] / (r[1:] * dr**2)
    main[0] = 1 + xi**2 * rp[0] / (r[0] * dr**2)
    A = sp.diags([lo, main, up], [-1, 0, 1], format="csc")
    return sla.spsolve(A, f)


def run(a, r0):
    dr = a.dr
    r = np.arange(dr, a.R0, dr)
    rho = np.exp(-0.5 * ((r - r0) / 5) ** 2)
    rho /= 2 * np.pi * (rho * r).sum() * dr
    rho *= a.N
    prev = None
    for it in range(a.iters):
        f = a.alpha * rho * (1 - rho / a.rf) if a.rf > 0 else a.alpha * rho
        f = np.clip(f, 0, None)
        u = np.clip(screened(f, r, dr, a.xi), 0, a.cap)
        nfun = lambda x: np.sqrt(1 + np.interp(x, r, u, right=0.0))
        tgt = a.ell / (np.sqrt(1 + u.max()) * max(r[np.argmax(rho)], 5))
        res = resonances(
            nfun, a.ell, a.R0, a.R0 + 100, dr=dr, target=tgt, k=10, vec=True
        )
        res = [
            x
            for x in res
            if x["gam"] > -1e-9 and x["gam"] / x["om"] < 1e-2 and x["rms"] < 0.6 * a.R0
        ]
        if not res:
            return None
        x = (
            min(res, key=lambda x: x["om"])
            if prev is None
            else min(res, key=lambda x: abs(x["rms"] - prev))
        )
        new = np.interp(r, x["r"], x["rho"]) * a.N / (2 * np.pi)
        rho = (1 - a.mix) * rho + a.mix * new
        prev = x["rms"]
    pk = r[np.argmax(rho)]
    return dict(
        rms=x["rms"],
        peak=pk,
        om=x["om"],
        gq=x["gam"] / x["om"],
        umax=u.max(),
        rhomax=rho.max(),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ell", type=int, default=11)
    ap.add_argument("--N", type=float, default=64.0)
    ap.add_argument("--alpha", type=float, default=1000.0)
    ap.add_argument("--rf", type=float, default=0.04)
    ap.add_argument("--xi", type=float, default=3.0)
    ap.add_argument("--cap", type=float, default=15.0)
    ap.add_argument("--R0", type=float, default=200.0)
    ap.add_argument("--dr", type=float, default=0.25)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--mix", type=float, default=0.3)
    ap.add_argument("--starts", default="20,36,60,90")
    a = ap.parse_args()
    print(
        f"scfband: ell {a.ell} N {a.N} alpha {a.alpha} rf {a.rf} xi {a.xi} cap {a.cap}",
        flush=True,
    )
    for r0 in [float(v) for v in a.starts.split(",")]:
        o = run(a, r0)
        print(
            f"  start r {r0:5.1f}: "
            + (
                "no trapped state"
                if o is None
                else f"peak r {o['peak']:6.1f} rms {o['rms']:6.1f} omega {o['om']:.4f} leak/omega {o['gq']:.2e} index max {o['umax']:.2f} rho max {o['rhomax']:.4f}"
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
