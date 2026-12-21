import argparse

import numpy as np
from scipy.optimize import brentq


def family(name, K, rc, w, p, m):
    def n(r):
        if name == "tanh":
            core = 0.5 * (1 - np.tanh((r - rc) / w))
        elif name == "pow":
            core = 1 / (1 + (r / rc) ** p)
        elif name == "gauss":
            core = np.exp(-((r / rc) ** p))
        elif name == "ramp":
            core = np.logaddexp(0, (rc - r) / w) / np.logaddexp(0, rc / w)
        return 1 + K * core + (2 * m / np.sqrt(r**2 + rc**2) if m else 0)

    return n


def qeff(n, r, om, ell):
    h = 1e-3 * r
    n0, np1, nm1 = n(r), n(r + h), n(r - h)
    d1 = (np1 - nm1) / (2 * h)
    d2 = (np1 - 2 * n0 + nm1) / h**2
    return (
        om**2 * n0**2
        - ell**2 / r**2
        + d1 / (2 * n0 * r)
        - 0.75 * (d1 / n0) ** 2
        + d2 / (2 * n0)
    )


def mode(n, ell, rmax, nr=0, N=20000, rmin=1e-4):
    r = np.linspace(rmax * rmin, rmax, N)
    nrv = n(r) * r
    pk = np.nonzero((np.diff(nrv)[:-1] > 0) & (np.diff(nrv)[1:] <= 0))[0]
    dp = np.nonzero((np.diff(nrv)[:-1] < 0) & (np.diff(nrv)[1:] >= 0))[0]
    if not len(pk) or not len(dp):
        return None
    ip, idp = pk[0] + 1, dp[0] + 1
    lo, hi = ell / nrv[ip] * 0.5, ell / nrv[idp]

    def segs(om):
        q = qeff(n, r, om, ell)
        s = np.sign(q)
        ch = np.nonzero(np.diff(s))[0]
        return q, ch

    def S(om):
        q, ch = segs(om)
        a = [c for c in ch if c < idp]
        if len(a) < 2:
            return -1e9
        i1, i2 = a[-2], a[-1]
        return (
            np.trapezoid(np.sqrt(np.clip(q[i1 : i2 + 1], 0, None)), r[i1 : i2 + 1])
            - (nr + 0.5) * np.pi
        )

    oms = np.linspace(lo, hi * 0.999999, 400)
    vals = np.array([S(o) for o in oms])
    k = np.nonzero((vals[:-1] < 0) & (vals[1:] >= 0))[0]
    if not len(k):
        return None
    om = brentq(S, oms[k[0]], oms[k[0] + 1], xtol=1e-12)
    q, ch = segs(om)
    a = [c for c in ch if c < idp]
    i1, i2 = a[-2], a[-1]
    b = [c for c in ch if c > i2]
    if not len(b):
        return None
    i3 = b[0]
    kap = np.trapezoid(np.sqrt(np.clip(-q[i2 : i3 + 1], 0, None)), r[i2 : i3 + 1])
    wq = om * n(r[i1 : i2 + 1]) ** 2 / np.sqrt(np.clip(q[i1 : i2 + 1], 1e-12, None))
    dw = 1e-4 * om
    dSdw = (S(om + dw) - S(om - dw)) / (2 * dw)
    T = np.exp(-2 * kap)
    gam = T / (2 * dSdw)
    rr = r[i1 : i2 + 1]
    rms = np.sqrt(np.trapezoid(rr**2 * wq, rr) / np.trapezoid(wq, rr))
    return dict(
        om=om,
        gam=gam,
        rms=rms,
        r1=r[i1],
        r2=r[i2],
        r3=r[i3],
        kap=kap,
        nedge=n(r[ip]),
        redge=r[ip],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fam", default="tanh")
    ap.add_argument("--K", type=float, default=1.0)
    ap.add_argument("--rc", type=float, default=40.0)
    ap.add_argument("--w", type=float, default=4.0)
    ap.add_argument("--p", type=float, default=2.0)
    ap.add_argument("--m", type=float, default=2.0)
    ap.add_argument("--ells", default="8,12,16,20")
    a = ap.parse_args()
    n = family(a.fam, a.K, a.rc, a.w, a.p, a.m)
    for ell in map(int, a.ells.split(",")):
        res = mode(n, ell, 20 * a.rc)
        if res is None:
            print(f"ell {ell}: no trapped mode")
            continue
        print(
            f"ell {ell}: omega {res['om']:.4f} leak {res['gam']:.3e} (exp(-2 kappa) {np.exp(-2 * res['kap']):.2e}) "
            f"omega*rms {res['om'] * res['rms']:.3f} turning r {res['r1']:.1f} {res['r2']:.1f} {res['r3']:.1f} n_edge {res['nedge']:.3f}"
        )


if __name__ == "__main__":
    main()
