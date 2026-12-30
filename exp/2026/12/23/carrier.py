"""Pair carrier response to uniform fields (periodic box, pairs seeded uniformly, no creation).

Pair-carrier steps 2-3: does the current V give a fourth-order response, and does it tell F from G?
Uniform p from an E vector (p_i = 2 A LV_i . e: site P = 64 A e), uniform C from a B vector (C_t = A NT_t . b:
site B = 8 A b), ns = n0 at every site. --qB turns on the force from B on V (pair_lorentz).
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../21"))
from cpppair import CppPair  # noqa: E402

# PairGeo's tables (adaptive_lattice.hpp)
LV = np.array(
    [[1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1], [2, 0, 0], [0, 2, 0], [0, 0, 2]]
)
W = np.array([3, 3, 3, 3, 1, 1, 1])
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


def site_PB(p, C):
    """site P (links, both ends: uniform -> 2 sum W LV p) and B (triangles), as the C++ computes them"""
    return 2 * (W * p[0]) @ LV, C[0] @ NT


def run(a, A, e, b, n0, qB=0.0):
    Cp = CppPair(a.n, a.n, 1e18, 1, 0.0, n_threads=a.nt, Mq=a.Mq)
    if qB:
        Cp.al.pair_lorentz(0, int(round(qB)))
    N = Cp.N
    p = np.tile(np.rint(A * LV @ e).astype(np.int64) * 2, (N, 1))
    C = np.tile(np.rint(A * NT @ b).astype(np.int64), (N, 1))
    Cp.al.set_pair_state(0, p, C, np.zeros((N, 3), np.int64), np.full(N, n0, np.int64))
    s0 = Cp.stats()
    Ks = []
    for _ in range(a.steps):
        Cp.step(1)
        Ks.append(Cp.stats()["K"])
    s = Cp.stats()
    P, B = site_PB(p, C)
    return dict(
        P=P,
        B=B,
        F=(P @ P - 8 * B @ B) / 2,
        G=np.sqrt(8) * abs(P @ B),
        Km=max(Ks),
        Kbar=float(np.mean(Ks)),
        books=s["books"] / s0["books"],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--n0", type=int, default=64)
    ap.add_argument("--Mq", type=int, default=65536)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--amps", default="100,200,400,800")
    ap.add_argument(
        "--qB",
        type=float,
        default=0.0,
        help="force from B on V: V turns about B / qB (0: off)",
    )
    ap.add_argument("--nt", type=int, default=8)
    a = ap.parse_args()
    y, z = np.eye(3)[1], np.eye(3)[2]
    k = np.sqrt(8)  # |b| / |e| for P^2 = 8 B^2: P = 64 A e, B = 8 A b
    cases = {
        "E only    (F>0)": (y, 0 * y),
        "B only    (F<0)": (0 * y, k * y),
        "E|B 2x B  (F<0)": (y, 2 * k * z),
        "E|B null  (0,0)": (y, k * z),
        "E||B      (G)  ": (y, k * y),
    }
    print(
        f"ns {a.n0} per site, Mq {a.Mq}, qB {a.qB:g}, box 2x{a.n}^3 periodic, {a.steps} steps; "
        "per A: Kmax / Kmax(qB 0), Kbar / Kbar(qB 0)",
        flush=True,
    )
    for name, (e, b) in cases.items():
        out = []
        for A in map(float, a.amps.split(",")):
            r = run(a, A, e, b, a.n0, a.qB)
            q = run(a, A, e, b, a.n0) if a.qB else r
            out.append(
                (
                    f"{r['Km'] / q['Km']:.4f},{r['Kbar'] / q['Kbar']:.4f}"
                    if q["Km"]
                    else f"K {r['Km']:.1e}"
                )
                + f" [{r['books']:.4f}]"
            )
        print(
            f"  {name} P {r['P'].tolist()} B {r['B'].tolist()} F {r['F']:.3g} G {r['G']:.3g}: "
            + "  ".join(out),
            flush=True,
        )


if __name__ == "__main__":
    main()
