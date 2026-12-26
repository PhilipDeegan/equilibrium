"""Banked pair creation (set_pair bq): counter-propagating pulses, amplitude scan at a fixed ceiling.

Each site banks 4 (wF F^2 + wG G^2) every step (exact integers); every bq x 4 ceil^4 banked takes one pair's
energy (e0 = 4 ceil) out of the site's p. Expectation: lost energy ~ A^4 (EH weak field), no threshold.
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../21"))

from cpppair import CppPair  # noqa: E402
from pol import energy, launch  # noqa: E402

# PairGeo triangle normals (adaptive_lattice.hpp): site B = C @ NT
NT = np.array(
    [
        [0, -1, 1],
        [0, 1, 1],
        [0, -1, -1],
        [0, 1, -1],
        [1, 0, -1],
        [-1, 0, -1],
        [1, 0, 1],
        [-1, 0, 1],
        [-1, 1, 0],
        [1, 1, 0],
        [-1, -1, 0],
        [1, -1, 0],
    ]
)


def run(r, ampf, Qd, pa, pb, ceil, bq, a, seed_ns=None, ret=False):
    """Free until the halves separate, keep the inner halves, then the rule. ceil None: free, track peak (site
    invariant and site B). seed_ns: pairs placed at the sites at the start of the rule (V 0). ret: end ns too.
    """
    D, nsep, ntot = a.D * r, a.sep * r, a.tot * r
    P, nx, x0 = launch(r, ampf, pa, pb, D, a.T)
    F = CppPair(nx, a.T, 1e18, Qd, 0.0, n_threads=a.nt, wF=a.wF, wG=a.wG)
    F.from_py(P)
    F.x = np.mod(np.rint(np.array(F.al[0].leaf_pos)[:, 0]).astype(int), 2 * nx)
    F.nb = np.array(F.al.leaf_nb_j(0))
    F.step(nsep)
    keep = (F.x > x0 - D) & (F.x < x0 + D)
    st = {k: F.arr(k) * keep[:, None] for k in ["p", "C", "V"]}
    st["ns"] = F.arr("ns")[:, 0] * keep
    if seed_ns is not None:
        st["ns"] = st["ns"] + seed_ns
    free = ceil is None
    Cp = CppPair(
        nx,
        a.T,
        1e18 if free else ceil,
        Qd,
        a.rf,
        S=getattr(a, "S", 100),
        n_threads=a.nt,
        wF=a.wF,
        wG=a.wG,
        bq=0 if free else bq,
        Mq=a.Mq,
        kc=a.kc,
    )
    Cp.al.set_pair_state(
        0, *[np.ascontiguousarray(st[k], dtype=np.int64) for k in ["p", "C", "V", "ns"]]
    )
    Cp.x, Cp.nb = F.x, F.nb
    B0 = Cp.stats()["books"]
    if a.sink and not free:
        Cp.al.pair_sink(0, True)
    if getattr(a, "qB", 0) and not free:
        Cp.al.pair_lorentz(0, a.qB)
    pkm = pkB = 0.0
    if free:
        for _ in range((ntot - nsep) // (5 * r)):
            Cp.step(5 * r)
            pkm = max(pkm, float(Cp.arr("ms").max()))
            pkB = max(pkB, float(np.linalg.norm(Cp.arr("C") @ NT, axis=1).max()))
        Cp.step((ntot - nsep) % (5 * r))
    else:
        Cp.step(ntot - nsep)
    far, mid = energy(Cp, x0, a.cut * r)
    s = Cp.stats()
    out = dict(
        far=far,
        mid=mid,
        made=s["created"],
        books=(s["books"] + Cp.al.pair_sunk(0)) / B0,
        sunk=Cp.al.pair_sunk(0),
        lost=s["lost"] / B0,
        pk=pkm,
        drawn=Cp.al.pair_drawn(0),
        owed=Cp.al.pair_owed(0),
        rest=s["rest"],
        K=s["K"],
        lostE=s["lost"],
        pkB=pkB,
    )
    if ret:
        out["ns"] = Cp.arr("ns")[:, 0].copy()
        out["x"] = Cp.x
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r", type=int, default=4)
    ap.add_argument("--amps", default="10,5,2.5,1.25")
    ap.add_argument(
        "--aref",
        type=float,
        default=10.0,
        help="ampf whose free y:y meeting peak sets ceil",
    )
    ap.add_argument(
        "--fc",
        type=float,
        default=1.0,
        help="ceil = fc x that peak (fixed over the scan)",
    )
    ap.add_argument("--bq", type=int, default=1)
    ap.add_argument("--S", type=int, default=100, help="V's resolution (1 / S)")
    ap.add_argument("--Mq", type=int, default=1)
    ap.add_argument("--kc", action="store_true")
    ap.add_argument(
        "--sink",
        action="store_true",
        help="remove created pairs at once (absorption control)",
    )
    ap.add_argument(
        "--tq",
        type=float,
        default=0.0,
        help="force from B on V: qB set so the turn per step is tq at the free y:y meeting's peak site B (0: off)",
    )
    ap.add_argument("--Qd0", type=int, default=80000000)
    ap.add_argument("--rf", type=float, default=0.5)
    ap.add_argument("--pairs", default="y:y,y:z")
    ap.add_argument("--D", type=int, default=300)
    ap.add_argument("--sep", type=int, default=300)
    ap.add_argument("--tot", type=int, default=1500)
    ap.add_argument("--cut", type=int, default=96)
    ap.add_argument("--T", type=int, default=2)
    ap.add_argument("--nt", type=int, default=6)
    ap.add_argument("--w", default="4,7")
    a = ap.parse_args()
    a.wF, a.wG = (int(v) for v in a.w.split(","))
    r = a.r
    t0 = time.time()
    Qref = int(round(a.Qd0 * a.aref)) * r * r
    ref = run(r, a.aref, Qref, "y", "y", None, 0, a)
    pk = ref["pk"]
    ceil = float(round(a.fc * pk))
    a.qB = int(round(ref["pkB"] / (2 * a.tq))) if a.tq > 0 else 0
    print(
        f"bank r {r} w {a.wF}:{a.wG} bq {a.bq} Mq {a.Mq} S {a.S} kc {int(a.kc)} sink {int(a.sink)} tq {a.tq:g} (qB {a.qB:.4g}): ceil {ceil:.0f} = {a.fc:g} x free y:y meeting peak at "
        f"ampf {a.aref:g}; {time.time() - t0:.0f}s",
        flush=True,
    )
    rows = {pr: [] for pr in a.pairs.split(",")}
    for ampf in [float(v) for v in a.amps.split(",")]:
        Qd = int(round(a.Qd0 * ampf)) * r * r
        sgl = {}
        for pn in {q for pr in rows for q in pr.split(":")}:
            f0 = run(r, ampf, Qd, pn, None, None, 0, a)
            f1 = run(r, ampf, Qd, pn, None, ceil, a.bq, a)
            sgl[pn] = (f0["far"], f1["far"], f0["pk"] / pk)
        for pr in rows:
            pa, pb = pr.split(":")
            t1 = time.time()
            f0 = run(r, ampf, Qd, pa, pb, None, 0, a)
            f1 = run(r, ampf, Qd, pa, pb, ceil, a.bq, a)
            sl = sgl[pa][0] - sgl[pa][1] + sgl[pb][0] - sgl[pb][1]
            dE = f0["far"] - f1["far"] - sl
            rows[pr].append((ampf, dE, dE / f0["far"]))
            print(
                f"  ampf {ampf:g} {pr}: meeting peak {f0['pk'] / pk:.3f}, singles peak "
                f"{sgl[pa][2]:.3f}/{sgl[pb][2]:.3f}; out {f1['far'] / f0['far']:.5f}, "
                f"singles lost {sl / f0['far']:.2e}, interaction lost {dE:.4e} ({dE / f0['far']:.3e} of out); "
                f"pairs {f1['made']}; books {f1['books']:.6f} lost {f1['lost']:.1e}; {time.time() - t1:.0f}s\n"
                f"    of free out: drawn {f1['drawn'] / f0['far']:.3e} = rest {f1['rest'] / f0['far']:.3e} + "
                f"current K {f1['K'] / f0['far']:.3e} + sunk {f1['sunk'] / f0['far']:.3e} + unplaced {f1['lostE'] / f0['far']:.3e} + returned "
                f"{(f1['drawn'] - f1['rest'] - f1['K'] - f1['sunk'] - f1['lostE']) / f0['far']:.3e}; far deficit "
                f"{(f0['far'] - f1['far']) / f0['far']:.3e}",
                flush=True,
            )
    for pr, rr in rows.items():
        A = np.array([x[0] for x in rr])
        E = np.array([x[1] for x in rr])
        ok = E > 0
        if ok.sum() >= 2:
            sE = np.polyfit(np.log(A[ok]), np.log(E[ok]), 1)[0]
            print(
                f"{pr}: slope d ln(interaction lost) / d ln A = {sE:.3f} (EH weak field: 4)"
            )
    if all(len(v) for v in rows.values()):
        last = {pr: v[-1][1] for pr, v in rows.items()}
        print(
            "smallest amplitude, interaction lost ratio "
            + " ".join(f"{k} {v:.4e}" for k, v in last.items())
        )


if __name__ == "__main__":
    main()
