import argparse

import numpy as np
from cconverge import FWD, MIR
from pol import launch
from cpppair import CppPair

LV = np.array(
    [[1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1], [2, 0, 0], [0, 2, 0], [0, 0, 2]],
    float,
)
W = np.array([3, 3, 3, 3, 1, 1, 1], float)
LEG_I = [
    [3, 0, 4],
    [2, 1, 4],
    [1, 2, 4],
    [0, 3, 4],
    [2, 0, 5],
    [3, 1, 5],
    [1, 3, 5],
    [0, 2, 5],
    [1, 0, 6],
    [3, 2, 6],
    [2, 3, 6],
    [0, 1, 6],
]
LEG_S = [
    [1, 1, -1],
    [1, 1, -1],
    [1, 1, -1],
    [1, 1, -1],
    [-1, 1, -1],
    [-1, 1, -1],
    [1, -1, -1],
    [1, -1, -1],
    [-1, 1, -1],
    [-1, 1, -1],
    [1, -1, -1],
    [1, -1, -1],
]
NT = np.array(
    [
        np.cross(LEG_S[t][0] * LV[LEG_I[t][0]], LEG_S[t][1] * LV[LEG_I[t][1]])
        for t in range(12)
    ]
)
NT = NT / np.linalg.norm(NT, axis=1)[:, None]


def site_vectors(Cp):
    p = Cp.arr("p").astype(float)
    C = Cp.arr("C").astype(float)
    pb = np.stack([p[Cp.nb[:, MIR[f]], i] for i, f in enumerate(FWD)], axis=1)
    P = ((p + pb) * W)[:, :, None] * LV[None]
    return P.sum(axis=1), (C[:, :, None] * NT[None]).sum(axis=1)


def stats(Cp, beta, tag):
    P, B = site_vectors(Cp)
    P2, B2 = (P**2).sum(1), (B**2).sum(1)
    F = (P2 - beta * B2) / 2
    G = np.sqrt(beta) * (P * B).sum(1)
    sc = (P2 + beta * B2).max() / 2
    print(
        f"  {tag}: max|F| {np.abs(F).max() / sc:.3f} max|G| {np.abs(G).max() / sc:.3f} (units of peak (P2+bB2)/2)"
        f"; P2 {P2.sum():.3e} bB2 {beta * B2.sum():.3e}",
        flush=True,
    )
    return F, G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r", type=int, default=2)
    ap.add_argument("--T", type=int, default=2)
    ap.add_argument("--nt", type=int, default=6)
    a = ap.parse_args()
    r = a.r
    D, nsep = 300 * r, 300 * r
    beta = None
    for pa, pb, n in [
        ("y", None, nsep),
        ("z", None, nsep),
        ("yz", None, nsep),
        ("y", "y", 0),
        ("y", "z", 0),
    ]:
        P, nx, x0 = launch(r, 10.0, pa, pb, D, a.T)
        Cp = CppPair(nx, a.T, 1e18, 10**9, 0.0, n_threads=a.nt)
        Cp.from_py(P)
        Cp.x = np.mod(np.rint(np.array(Cp.al[0].leaf_pos)[:, 0]).astype(int), 2 * nx)
        Cp.nb = np.array(Cp.al.leaf_nb_j(0))
        if pb is None:
            Cp.step(n)
            if beta is None:
                Pv, Bv = site_vectors(Cp)
                beta = (Pv**2).sum() / (Bv**2).sum()
                print(
                    f"beta = sum|P|^2 / sum|B|^2 = {beta:.6f} (single y pulse after {n} steps)",
                    flush=True,
                )
            stats(Cp, beta, f"single {pa}")
        else:
            Cp.step(nsep)
            keep = (Cp.x > x0 - D) & (Cp.x < x0 + D)
            st = [
                np.ascontiguousarray(Cp.arr(k) * keep[:, None]) for k in ["p", "C", "V"]
            ]
            Cp.al.set_pair_state(
                0, *st, np.ascontiguousarray(Cp.arr("ns")[:, 0] * keep)
            )
            best = None
            for k in range(40):
                Cp.step(25 * r)
                P2B = site_vectors(Cp)
                ov = np.abs(Cp.x - x0) < 64 * r
                e = ((P2B[0] ** 2).sum(1) + beta * (P2B[1] ** 2).sum(1))[ov].sum()
                if best is None or e > best[0]:
                    best = (e, k)
            print(
                f"  meeting {pa}:{pb} probed every {25 * r} steps; overlap peak at probe {best[1]}",
                flush=True,
            )
            Cp2 = CppPair(nx, a.T, 1e18, 10**9, 0.0, n_threads=a.nt)
            Cp2.from_py(P)
            Cp2.x, Cp2.nb = Cp.x, Cp.nb
            Cp2.step(nsep)
            Cp2.al.set_pair_state(
                0,
                *[
                    np.ascontiguousarray(Cp2.arr(k) * keep[:, None])
                    for k in ["p", "C", "V"]
                ],
                np.ascontiguousarray(Cp2.arr("ns")[:, 0] * keep),
            )
            Cp2.step(25 * r * (best[1] + 1))
            stats(Cp2, beta, f"meeting {pa}:{pb} at overlap peak")


if __name__ == "__main__":
    main()
