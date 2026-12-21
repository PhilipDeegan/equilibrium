import argparse

import numpy as np
from qnm import resonances


def bg(r, K, rc, w):
    return K * 0.5 * (1 - np.tanh((r - rc) / w))


def smooth(f, dr, s):
    if s <= 0:
        return f
    k = np.exp(-0.5 * (np.arange(-4 * s, 4 * s + dr, dr) / s) ** 2)
    return np.convolve(f, k / k.sum(), mode="same")


def pick(res, prev, rc):
    c = [x for x in res if x["rms"] < 1.5 * rc and x["gam"] > -1e-9]
    if not c:
        return None
    if prev is None:
        return c[0]
    return max(
        c,
        key=lambda x: (np.sqrt(x["rho"] * prev)).sum()
        / np.sqrt(x["rho"].sum() * prev.sum()),
    )


def run(a, j, K0, A, Z):
    r = np.arange(a.dr, a.R0 + 100, a.dr)
    dn = np.zeros_like(r)
    prev, om = None, None
    target = a.target
    hist = []
    for it in range(a.it):
        Kb = K0 * max(0.0, 1 - it / max(1, a.fade)) if a.fade else K0
        tab = 1 + bg(r, Kb, a.rc, a.w) + dn
        n = lambda x, tab=tab: np.interp(x, r, tab)
        res = resonances(
            n, a.ell, a.R0, a.R0 + 100, a.dr, target=target, k=12, vec=True
        )
        if prev is None:
            c = sorted(
                [x for x in res if x["rms"] < 1.5 * a.rc and x["gam"] > -1e-9],
                key=lambda x: x["om"],
            )
            if len(c) <= j:
                return None, hist
            x = c[j]
        else:
            x = pick(res, prev, getattr(a, "rsel", a.rc))
            if x is None:
                return None, hist
        prev = x["rho"]
        target = x["om"]
        new = A * smooth(x["rho"], a.dr, a.s) / Z
        if a.nmax > 0:
            new = a.nmax * np.tanh(new / a.nmax)
        dn = (1 - a.mix) * dn + a.mix * new
        hist.append(
            (it, Kb, x["om"], x["gam"] / x["om"], x["rms"], dn.max(), r[np.argmax(dn)])
        )
    return x, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ell", type=int, default=11)
    ap.add_argument("--K0", type=float, default=3.0)
    ap.add_argument("--rc", type=float, default=40.0)
    ap.add_argument("--w", type=float, default=4.0)
    ap.add_argument("--A", type=float, default=3.0)
    ap.add_argument("--s", type=float, default=2.0)
    ap.add_argument("--mix", type=float, default=0.3)
    ap.add_argument("--it", type=int, default=60)
    ap.add_argument("--fade", type=int, default=30)
    ap.add_argument("--states", default="0,1,2")
    ap.add_argument("--R0", type=float, default=160.0)
    ap.add_argument("--dr", type=float, default=0.2)
    ap.add_argument("--target", type=float, default=0.08)
    ap.add_argument("--nmax", type=float, default=0.0)
    a = ap.parse_args()
    r = np.arange(a.dr, a.R0 + 100, a.dr)
    n0 = lambda x: np.interp(x, r, 1 + bg(r, a.K0, a.rc, a.w))
    res = resonances(n0, a.ell, a.R0, a.R0 + 100, a.dr, target=a.target, k=12, vec=True)
    g = sorted(
        [x for x in res if x["rms"] < 1.5 * a.rc and x["gam"] > -1e-9],
        key=lambda x: x["om"],
    )[0]
    Z = smooth(g["rho"], a.dr, a.s).max()
    print(
        f"scf: ell {a.ell}, imposed tanh K0 {a.K0} rc {a.rc} w {a.w} faded to 0 over {a.fade} iterations; self term dn = A rho_smooth(s {a.s}) / Z, A {a.A}, floor (index cap) {a.nmax or 'none'} "
        f"(Z = fixed-profile ground peak); mix {a.mix}",
        flush=True,
    )
    for j in map(int, a.states.split(",")):
        x, hist = run(a, j, a.K0, a.A, Z)
        print(f" state {j}:", flush=True)
        for h in hist[:: max(1, len(hist) // 8)] + hist[-1:]:
            print(
                f"   it {h[0]:3d} K_imposed {h[1]:.2f}: omega {h[2]:.4f} g/w {h[3]:.2e} rms {h[4]:.1f} dn max {h[5]:.2f} at r {h[6]:.1f}",
                flush=True,
            )
        if x is None:
            print("   lost (no trapped state)")


if __name__ == "__main__":
    main()
