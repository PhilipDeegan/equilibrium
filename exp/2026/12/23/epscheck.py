"""pair_eps check: plane pulse, eps unset vs eps = 1 (bit-exact) vs uniform eps (speed / sqrt eps, books)."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../21"))

from cpppair import CppPair  # noqa: E402

LV = np.array(
    [[1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1], [2, 0, 0], [0, 2, 0], [0, 0, 2]],
    float,
)
WV = np.array([3, 3, 3, 3, 1, 1, 1], float)


def make(eps, Edn=8, nx=200, T=2, lam=16.0):
    Cp = CppPair(nx, T, 1e18, 10**9, 0.0, n_threads=4)
    N = Cp.N
    pos = np.array(Cp.al[0].leaf_pos, float)
    p = np.zeros((N, 7), np.int64)
    for i in range(7):
        x = pos[:, 0] + LV[i, 0] / 2
        a = 1e6 * np.exp(-(x**2) / (2 * (lam) ** 2)) * np.cos(2 * np.pi * x / lam)
        p[:, i] = 2 * np.rint(a * LV[i, 1] / 2).astype(np.int64)
    z = lambda k: np.zeros((N, k), np.int64)  # noqa: E731
    Cp.al.set_pair_state(0, p, z(12), z(3), np.zeros(N, np.int64))
    if eps is not None:
        Cp.al.pair_eps(0, np.full((N, 7), int(round(eps * Edn)), np.int64), Edn)
    return Cp, pos


def front(Cp, pos):
    pp = Cp.arr("p").astype(float)
    CC = Cp.arr("C").astype(float)
    e = (WV[None, :] * pp**2).sum(1) + (CC**2).sum(1)
    r = pos[:, 0] > 0
    return (e[r] * pos[r, 0]).sum() / e[r].sum()


runs = {}
for name, eps in [("unset", None), ("eps 1", 1.0), ("eps 4", 4.0), ("eps 2.25", 2.25)]:
    Cp, pos = make(eps)
    B0 = Cp.stats()["books"]
    xs = []
    for s in (100, 200, 300):
        Cp.step(100)
        xs.append(front(Cp, pos))
    v = (xs[2] - xs[0]) / 200
    runs[name] = (Cp.arr("p"), Cp.arr("C"))
    print(
        f"{name}: right-half centroid {xs[0]:.2f} {xs[1]:.2f} {xs[2]:.2f}; speed {v:.4f}; books {Cp.stats()['books'] / B0:.7f}"
    )
d = sum(int((runs["unset"][k] != runs["eps 1"][k]).sum()) for k in range(2))
print(f"eps 1 vs unset after 300 steps: mismatched entries {d}")
