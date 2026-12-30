import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "12/07/receiver"))
from big_antenna import HEX, build


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=36)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--mlo", type=float, default=2.0)
    ap.add_argument("--mhi", type=float, default=6.0)
    ap.add_argument("--t", type=float, default=600.0)
    ap.add_argument("--kick2", type=float, default=0.0)
    ap.add_argument("--dt", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--q", type=float, default=1.0)
    ap.add_argument("--mixed", type=int, default=0)
    ap.add_argument("--rand", type=int, default=0)
    a = ap.parse_args()
    n, dt = a.n, a.dt
    C, _ = build(n)
    CT = C.T.tocsr()
    H = [tuple(h) for h in HEX]
    g = [int(round((j + 0.5) * n / a.k)) for j in range(a.k)]
    rows, cols, vals = [], [], []
    rd = np.random.default_rng(a.seed + 100)
    sites = [(x, y, z) for x in g for y in g for z in g]
    if a.rand:
        sites = [tuple(int(c) for c in rd.integers(0, n, 3)) for _ in sites]
    for i, (x, y, z) in enumerate(sites):
        ax = int(rd.integers(3)) if a.mixed else 2
        sg = float(rd.choice([-1, 1])) if a.mixed else 1.0
        p0 = [x, y, z]
        p1 = list(p0)
        p1[ax] = (p1[ax] + 1) % n
        e0 = (p0[0] * n + p0[1]) * n + p0[2]
        e1 = (p1[0] * n + p1[1]) * n + p1[2]
        oth = [d for d in range(3) if d != ax]
        for s1 in (-1, 1):
            for s2 in (-1, 1):
                h0 = [0, 0, 0]
                h0[oth[0]], h0[oth[1]], h0[ax] = s1, s2, 1
                h1 = list(h0)
                h1[ax] = -1
                rows += [i, i]
                cols += [e0 * 8 + H.index(tuple(h0)), e1 * 8 + H.index(tuple(h1))]
                vals += [-0.25 * sg, 0.25 * sg]
    K = a.k**3
    Hm = csr_matrix((vals, (rows, cols)), shape=(K, C.shape[1]))
    HT = Hm.T.tocsr()
    rng = np.random.default_rng(a.seed)
    m = (
        rng.uniform(a.mlo, a.mhi, K)
        if a.rand
        else rng.permutation(np.linspace(a.mlo, a.mhi, K))
    )
    E = np.zeros(C.shape[1])
    B = np.zeros(C.shape[0])
    v = np.full(K, 0.1)
    q = a.q
    W0 = 0.5 * (m * v * v).sum()
    print(
        f"phase mixing: {K} IDEALISED receivers (12-07 pair hop stand-in, q {a.q}{", hop axis and sign random" if a.mixed else ", all hops +z"}) {"at random sites, m drawn uniformly" if a.rand else f"spaced {n / a.k:.0f} cells"} in a periodic {n}^3 box, "
        f"own frequencies 0.515/sqrt(m), m {a.mlo}-{a.mhi} (omega {0.515 / np.sqrt(a.mhi):.3f}-{0.515 / np.sqrt(a.mlo):.3f}); all kicked v 0.1 at t 0"
        + (f", kicked again at t {a.kick2}" if a.kick2 else "")
        + "; no damping anywhere (closed box)",
        flush=True,
    )
    print(
        "  window | collective current |mean v| rms | per-receiver v rms | coherence | receiver kinetic share of the initial energy",
        flush=True,
    )
    win = int(20 / dt)
    mv, iv, ke = [], [], []
    t0 = time.time()
    for s in range(int(a.t / dt)):
        if a.kick2 and s == int(a.kick2 / dt):
            v += 0.1
        B -= dt * (C @ E)
        E += dt * (CT @ B) - dt * q * (HT @ v)
        v += dt * q * (Hm @ E) / m
        mv.append(v.mean() ** 2)
        iv.append((v * v).mean())
        ke.append(0.5 * (m * v * v).sum())
        if len(mv) == win:
            cm, ci = np.sqrt(np.mean(mv)), np.sqrt(np.mean(iv))
            tt = (s + 1) * dt
            print(
                f"  t {tt - 20:5.0f}-{tt:5.0f} | {cm:.4f} | {ci:.4f} | {cm / ci:.3f} | {np.mean(ke) / W0:.3f}  ({time.time() - t0:.0f}s)",
                flush=True,
            )
            mv, iv, ke = [], [], []


if __name__ == "__main__":
    main()
