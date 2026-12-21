import argparse
import time

import numpy as np
from cconverge import WV, site_mag
from cpppair import CppPair
from sitevec import KV, klaunch

PV = {
    "y": np.array([0, 1.0, 0]),
    "z": np.array([0, 0, 1.0]),
    "yz": np.array([0, 1.0, 1.0]) / np.sqrt(2),
    "-y": np.array([0, -1.0, 0]),
}


def launch(r, ampf, pa, pb, D, T):
    lam, sig = 16.0 * r, 32.0 * r
    nx = 640 * r
    x0 = float(nx)
    amp = ampf * 1.3e5 * lam / 32
    P = KV((nx, T, T), 1e18, 10**9, 0.0)
    for xc, pn in [(x0 - D, pa), (x0 + D, pb)]:
        if pn is None:
            continue
        klaunch(
            P,
            lambda xx, xc=xc: amp
            * np.exp(-((xx - xc) ** 2) / (2 * sig**2))
            * np.cos(2 * np.pi * (xx - xc) / lam),
            PV[pn],
            1.0,
        )
    return P, nx, x0


def energy(Cp, x0, cut):
    p = Cp.arr("p").astype(float)
    e = (WV[None, :] * p**2).sum(axis=1)
    far = np.abs(Cp.x - x0) > cut
    return e[far].sum(), e[~far].sum()


def run(r, ampf, Qd, pa, pb, ceil, a, nsep, ntot):
    D = a.D * r
    P, nx, x0 = launch(r, ampf, pa, pb, D, a.T)
    F = CppPair(nx, a.T, 1e18, Qd, 0.0, n_threads=a.nt, wF=a.wF, wG=a.wG)
    F.from_py(P)
    F.x = np.mod(np.rint(np.array(F.al[0].leaf_pos)[:, 0]).astype(int), 2 * nx)
    F.nb = np.array(F.al.leaf_nb_j(0))
    F.step(nsep)
    keep = (F.x > x0 - D) & (F.x < x0 + D)
    st = {k: F.arr(k) * keep[:, None] for k in ["p", "C", "V"]}
    st["ns"] = F.arr("ns")[:, 0] * keep
    pk1 = float(site_mag(F).max())
    Cp = CppPair(
        nx, a.T, ceil if ceil else 1e18, Qd, a.rf, n_threads=a.nt, wF=a.wF, wG=a.wG
    )
    Cp.al.set_pair_state(
        0,
        *[np.ascontiguousarray(st[k], dtype=np.int64) for k in ["p", "C", "V", "ns"]],
    )
    Cp.x, Cp.nb = F.x, F.nb
    B0 = Cp.stats()["books"]
    pkm = 0.0
    if a.wF + a.wG > 0 and ceil is None:
        for _ in range((ntot - nsep) // (5 * r)):
            Cp.step(5 * r)
            pkm = max(pkm, float(Cp.arr("ms").max()))
        Cp.step((ntot - nsep) % (5 * r))
    else:
        Cp.step(ntot - nsep)
    far, mid = energy(Cp, x0, a.cut * r)
    s = Cp.stats()
    return far, mid, s["created"], s["books"] / B0, s["lost"] / B0, pkm if pkm else pk1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r", type=int, default=4)
    ap.add_argument("--ampf", type=float, default=10.0)
    ap.add_argument("--Qd0", type=int, default=80000000)
    ap.add_argument("--rf", type=float, default=0.5)
    ap.add_argument("--fs", default="1.1,1.3,0.9")
    ap.add_argument("--pairs", default="y:y,y:z,y:yz,y:-y")
    ap.add_argument("--D", type=int, default=300)
    ap.add_argument("--sep", type=int, default=300)
    ap.add_argument("--tot", type=int, default=1500)
    ap.add_argument("--cut", type=int, default=96)
    ap.add_argument("--T", type=int, default=2)
    ap.add_argument("--nt", type=int, default=6)
    ap.add_argument("--w", default="0,0")
    a = ap.parse_args()
    a.wF, a.wG = (int(v) for v in a.w.split(","))
    r = a.r
    Qd = int(round(a.Qd0 * a.ampf)) * r * r
    nsep, ntot = a.sep * r, a.tot * r
    t0 = time.time()
    free1 = {}
    pk = 0.0
    for pn in {q for pr in a.pairs.split(",") for q in pr.split(":")}:
        f, m, *_, pk1 = run(r, a.ampf, Qd, pn, None, None, a, nsep, ntot)
        free1[pn] = f
        pk = max(pk, pk1)
    if a.wF + a.wG > 0:
        sp = {pn: run(r, a.ampf, Qd, pn, None, None, a, nsep, ntot)[5] for pn in free1}
        pk = run(r, a.ampf, Qd, "y", "y", None, a, nsep, ntot)[5]
        mt = {
            pr: run(r, a.ampf, Qd, *pr.split(":"), None, a, nsep, ntot)[5] / pk
            for pr in a.pairs.split(",")
        }
        print(
            f"invariant clip wF {a.wF} wG {a.wG}: reference = peak over the free y:y meeting {pk:.0f}; singles "
            + " ".join(f"{k} {v / pk:.3f}" for k, v in sorted(sp.items()))
            + "; meetings "
            + " ".join(f"{k} {v:.3f}" for k, v in mt.items()),
            flush=True,
        )
    print(
        f"pol r {r} ampf {a.ampf} Qd {Qd:.2e} D {a.D * r} sep {nsep} tot {ntot} cut {a.cut * r}; "
        f"single travelling peak {pk:.0f}; free singles "
        + " ".join(f"{k} {v:.4g}" for k, v in sorted(free1.items()))
        + f"; {time.time() - t0:.0f}s",
        flush=True,
    )
    for fc in [float(v) for v in a.fs.split(",")]:
        ceil = fc * pk
        single = {}
        for pn in free1:
            far, mid, made, bk, lost, _ = run(
                r, a.ampf, Qd, pn, None, ceil, a, nsep, ntot
            )
            single[pn] = far / free1[pn]
        for pr in a.pairs.split(","):
            pa, pb = pr.split(":")
            t1 = time.time()
            ff, fm, *_ = run(r, a.ampf, Qd, pa, pb, None, a, nsep, ntot)
            far, mid, made, bk, lost, _ = run(
                r, a.ampf, Qd, pa, pb, ceil, a, nsep, ntot
            )
            exp = (single[pa] * free1[pa] + single[pb] * free1[pb]) / (
                free1[pa] + free1[pb]
            )
            print(
                f"  f {fc:g} {pa}:{pb}: pair out {far / ff:.4f} singles {single[pa]:.4f}/{single[pb]:.4f} "
                f"-> interaction loss {exp - far / ff:.4f}; mid {mid / ff:.2e} (free {fm / ff:.1e}); "
                f"pairs {made}; books {bk:.6f} lost {lost:.1e}; {time.time() - t1:.0f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
