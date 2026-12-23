"""Pair carrier response to uniform fields (periodic box, pairs seeded uniformly, no creation).

Step 2 of the pair-carrier plan: does the current V alone give a fourth-order response, and does it see B?
Uniform p from an E vector (p_i = A LV_i . e), uniform C from a B vector (C_t = A NT_t . b), ns = n0 at every site.
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../21"))
from cpppair import CppPair  # noqa: E402

LV = np.array(
    [[1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
)
NT = np.array(
    [
        [0, -1, 1],
        [0, 1, 1],
        [0, -1, -1],
        [0, 1, -1],
        [-1, 0, 1],
        [1, 0, 1],
        [-1, 0, -1],
        [1, 0, -1],
        [-1, 1, 0],
        [1, 1, 0],
        [-1, -1, 0],
        [1, -1, 0],
    ]
)


def run(a, A, e, b, n0):
    Cp = CppPair(a.n, a.n, 1e18, 1, 0.0, n_threads=a.nt, Mq=a.Mq)
    N = Cp.N
    p = np.tile(
        np.rint(A * LV @ e).astype(np.int64) * 2, (N, 1)
    )  # p moves in steps of 2
    C = np.tile(np.rint(A * NT @ b).astype(np.int64), (N, 1))
    Cp.al.set_pair_state(0, p, C, np.zeros((N, 3), np.int64), np.full(N, n0, np.int64))
    s0 = Cp.stats()
    Km, Hs = 0.0, []
    for _ in range(a.steps):
        Cp.step(1)
        s = Cp.stats()
        Km = max(Km, s["K"])
        Hs.append(s["H"])
    s = Cp.stats()
    return dict(
        H0=s0["H"],
        Km=Km,
        Hmin=min(Hs),
        books=(s["books"] / s0["books"]) if s0["books"] else 1,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--n0", type=int, default=64)
    ap.add_argument("--Mq", type=int, default=1)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--amps", default="100,200,400,800")
    ap.add_argument("--nt", type=int, default=8)
    a = ap.parse_args()
    x, y, z = np.eye(3)
    cases = {
        "E only": (y, 0 * y),
        "B only": (0 * y, y),
        "E||B (G)": (y, y / np.sqrt(8)),
        "E|B (F)": (y, z / np.sqrt(8)),
    }
    for n0 in (0, a.n0):
        print(f"ns {n0} per site, Mq {a.Mq}, box 2x{a.n}^3 periodic", flush=True)
        for name, (e, b) in cases.items():
            row = [run(a, float(A), e, b, n0) for A in a.amps.split(",")]
            Km = np.array([r["Km"] for r in row])
            sl = (
                np.diff(np.log(np.maximum(Km, 1e-300))) / np.log(2)
                if Km.min() > 0
                else np.zeros(0)
            )
            print(
                f"  {name:9s} H0 {row[0]['H0']:.3e} Kmax/H0 "
                + " ".join(
                    f"{r['Km'] / r['H0']:.4e}" if r["H0"] else f"{r['Km']:.2e}"
                    for r in row
                )
                + f"; Hmin/H0 {row[-1]['Hmin'] / row[-1]['H0']:.4f}; slope {np.round(sl, 3)}; books "
                + " ".join(f"{r['books']:.6f}" for r in row),
                flush=True,
            )


if __name__ == "__main__":
    main()
