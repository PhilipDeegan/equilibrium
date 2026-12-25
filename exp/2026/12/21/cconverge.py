import argparse
import time

import numpy as np
from cpppair import CppPair
from sitevec import KV, POLS, klaunch

FWD = [7, 6, 5, 4, 9, 11, 13]
MIR = {7: 0, 6: 1, 5: 2, 4: 3, 9: 8, 11: 10, 13: 12}
WV = np.array([3, 3, 3, 3, 1, 1, 1], dtype=float)


def setup(
    r, ampf, ceil, Qd, rf, pol, T, nt, shift=0.0, Mq=1, band=0.0, seed=0, iD=0, kc=False
):
    lam, sig = 16.0 * r, 32.0 * r
    nx = 640 * r
    x0 = float(nx) + shift
    amp = ampf * 1.3e5 * lam / 32
    prof = (
        lambda xx: amp
        * np.exp(-((xx - x0) ** 2) / (2 * sig**2))
        * np.cos(2 * np.pi * (xx - x0) / lam)
    )
    P = KV((nx, T, T), 1e18, 10**9, 0.0)
    klaunch(P, prof, POLS[pol], 1.0)
    Cp = CppPair(
        nx, T, ceil, Qd, rf, n_threads=nt, Mq=Mq, band=band, seed=seed, iD=iD, kc=kc
    )
    Cp.from_py(P)
    Cp.x = np.mod(np.rint(np.array(Cp.al[0].leaf_pos)[:, 0]).astype(int), 2 * nx)
    Cp.nb = np.array(Cp.al.leaf_nb_j(0))
    return Cp, x0


def site_mag(Cp):
    p = Cp.arr("p").astype(float)
    q = WV[None, :] * p**2
    m2 = q.sum(axis=1)
    for i, f in enumerate(FWD):
        m2 = m2 + q[Cp.nb[:, MIR[f]], i]
    return np.sqrt(m2 / 32)


def out(Cp, x0, r):
    p = Cp.arr("p").astype(float)
    e = (WV[None, :] * p**2).sum(axis=1)
    cut = 212 * r
    return (
        e[Cp.x > x0 + cut].sum(),
        e[Cp.x < x0 - cut].sum(),
        e[np.abs(Cp.x - x0) <= cut].sum(),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rs", default="1,2,4")
    ap.add_argument("--fs", default="0.8,0.4")
    ap.add_argument("--rf", type=float, default=0.5)
    ap.add_argument("--Qd0", type=int, default=80000000)
    ap.add_argument("--pols", default="y")
    ap.add_argument("--ampf", type=float, default=1.0)
    ap.add_argument("--T", type=int, default=2)
    ap.add_argument("--nt", type=int, default=8)
    ap.add_argument("--shifts", default="0")
    ap.add_argument("--Mq", type=int, default=1)
    ap.add_argument("--band", type=float, default=0.0)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--iD", type=int, default=0)
    ap.add_argument("--kc", action="store_true")
    a = ap.parse_args()
    for r in [int(v) for v in a.rs.split(",")]:
        t0 = time.time()
        Qd = int(round(a.Qd0 * a.ampf)) * r * r
        Cp, x0 = setup(r, a.ampf, 1e18, Qd, 0.0, "y", a.T, a.nt)
        pk = 0.0
        for _ in range(100 * r):
            Cp.step(1)
            pk = max(pk, float(site_mag(Cp).max()))
        free = {}
        for pn in a.pols.split(","):
            Cp, x0 = setup(r, a.ampf, 1e18, Qd, 0.0, pn, a.T, a.nt)
            Cp.step(1200 * r)
            free[pn] = out(Cp, x0, r)
        print(
            f"cconverge (C++) r {r}: lam {16 * r} steps {1200 * r} Qd {Qd:.2e} ampf {a.ampf} T {a.T}, site peak {pk:.0f}, "
            f"rf {a.rf} Mq {a.Mq} band {a.band} iD {a.iD} kc {a.kc}; free {time.time() - t0:.0f}s",
            flush=True,
        )
        for f in [float(v) for v in a.fs.split(",")]:
            for pn, sh, sd in [
                (pn, float(sh), int(sd))
                for pn in a.pols.split(",")
                for sh in a.shifts.split(",")
                for sd in a.seeds.split(",")
            ]:
                t1 = time.time()
                Cp, x0 = setup(
                    r,
                    a.ampf,
                    f * pk,
                    Qd,
                    a.rf,
                    pn,
                    a.T,
                    a.nt,
                    sh,
                    a.Mq,
                    a.band,
                    sd,
                    a.iD,
                    a.kc,
                )
                B0 = Cp.stats()["books"]
                Cp.step(1200 * r)
                er, el, mid = out(Cp, x0, r)
                st = Cp.stats()
                ns = Cp.arr("ns")
                print(
                    f"  r {r} f {f:g} pol {pn} shift {sh:g} seed {sd}: light out {er / free[pn][0]:.4f} / {el / free[pn][1]:.4f}; current "
                    f"{st['K'] / B0:.4f} rest {st['rest'] / B0:.4f} middle {mid / B0:.4f}; books {st['books'] / B0:.6f} lost "
                    f"{st['lost'] / B0:.1e}; pairs per unit length {st['created'] / a.Mq / r / (a.T / 2) ** 2:.4e}, max per site "
                    f"{ns.max() / a.Mq:.3e}; {time.time() - t1:.0f}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
