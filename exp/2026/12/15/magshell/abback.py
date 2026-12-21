import argparse
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "14/jeans"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "12/07/receiver"))
from cube import geometry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--A", default="A_torus.npy")
    ap.add_argument("--flux", type=float, default=27.2)
    ap.add_argument("--qflux", default="0,1,2")
    ap.add_argument("--kappa", type=float, default=0.0)
    ap.add_argument("--R0", type=float, default=10.0)
    ap.add_argument("--ra", type=float, default=3.0)
    ap.add_argument("--k", type=float, default=0.8)
    ap.add_argument("--width", type=float, default=3.5)
    ap.add_argument("--t", type=float, default=30.0)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--screen", type=float, default=12.0)
    ap.add_argument("--sponge", type=float, default=8.0)
    ap.add_argument("--noabs", action="store_true")
    ap.add_argument("--fluxscale", default="")
    a = ap.parse_args()
    n, dt = a.n, a.dt
    t0 = time.time()
    C, bpos, ev, od, ppos = geometry(n)
    CT = C.T.tocsr()
    A0 = np.load(a.A)
    B0 = np.load(a.A.replace(".npy", "_B.npy"))
    m0 = np.load(a.A.replace(".npy", "_m.npy"))
    E0 = np.load(a.A.replace(".npy", "_E.npy"))
    iv = (
        lambda p: (
            (np.floor(p[:, 0]).astype(int) % n) * n + np.floor(p[:, 1]).astype(int) % n
        )
        * n
        + np.floor(p[:, 2]).astype(int) % n
    )
    N = n**3
    ie, io = iv(ev + 0.25), N + iv(od)
    nb = len(ie)
    pos = np.concatenate(
        [
            np.stack(np.unravel_index(np.arange(N), (n, n, n)), 1).astype(float),
            np.stack(np.unravel_index(np.arange(N), (n, n, n)), 1) + 0.5,
        ]
    )
    cen = n / 2
    q = pos - cen
    dtube = np.hypot(np.hypot(q[:, 0], q[:, 1]) - a.R0, q[:, 2])
    block = dtube < a.ra + 1.0
    keep = (~block[ie] & ~block[io]).astype(float)
    D = sp.csr_matrix(
        (
            np.concatenate([np.ones(nb), -np.ones(nb)]),
            (np.concatenate([ie, io]), np.concatenate([np.arange(nb)] * 2)),
        ),
        shape=(2 * N, nb),
    )
    bord = np.min(np.minimum(pos, n - 1 - pos), axis=1)
    gam = np.clip((8 - bord) / 8, 0, 1) ** 2 * 2.0
    dist = lambda p: np.min(np.minimum(p, n - p), axis=1)
    db = np.exp(-0.5 * np.clip((a.sponge - dist(bpos)) / a.sponge, 0, 1) ** 2 * dt)
    dp = np.exp(-0.5 * np.clip((a.sponge - dist(ppos)) / a.sponge, 0, 1) ** 2 * dt)
    if a.noabs:
        gam = 0 * gam
        db = 0 * db + 1
        dp = 0 * dp + 1
    x0 = np.array([cen + a.R0, cen, cen - 16])
    d = pos - x0
    psi0 = np.exp(
        -(d[:, 0] ** 2 + d[:, 1] ** 2) / (2 * (2 * a.width) ** 2)
        - d[:, 2] ** 2 / (2 * a.width**2)
        + 1j * a.k * pos[:, 2]
    )
    psi0[block] = 0
    psi0[pos[:, 2] > cen - a.ra - 3] = 0
    psi0 /= np.linalg.norm(psi0)
    reg = ~block & (pos[:, 2] < cen - a.ra - 2)
    kr = (keep > 0) & reg[ie] & reg[io]
    G = sp.csr_matrix(
        (np.arange(1, kr.sum() + 1, dtype=float), (ie[kr], io[kr])),
        shape=(2 * N, 2 * N),
    )
    G = (G + G.T).tocsr()
    bidx = np.nonzero(kr)[0]
    from scipy.sparse.csgraph import breadth_first_order

    root = int(np.argmin(np.linalg.norm(pos - x0, axis=1)))
    order_, pred = breadth_first_order(
        G, root, directed=False, return_predecessors=True
    )
    chi = np.zeros(2 * N)
    for v in order_[1:]:
        u = pred[v]
        b = bidx[int(G[u, v]) - 1]
        chi[v] = chi[u] - A0[b] if v >= N else chi[u] + A0[b]
    scr = (np.abs(pos[:, 1] - cen) < 0.75) & (
        np.abs(pos[:, 2] - (cen + a.screen)) < 0.75
    )
    xs = pos[scr, 0] - cen
    order = np.argsort(xs)
    lap = (D @ D.T).tocsr()
    Pe = sp.csr_matrix((np.ones(nb), (ie, np.arange(nb))), shape=(2 * N, nb))
    Po = sp.csr_matrix((np.ones(nb), (io, np.arange(nb))), shape=(2 * N, nb))
    print(
        f"AB carrier WITH back-reaction: carrier flow feeds the bonds (dE/dt = C^T(B - m) - J, dA/dt = -E), kappa {a.kappa} "
        f"(carrier weight in the shared energy); k {a.k}, screen {a.screen} | {time.time() - t0:.0f}s",
        flush=True,
    )
    pats = {}
    A00, B00, m00, E00 = A0, B0, m0, E0
    runs = (
        [(1.0, float(v)) for v in a.fluxscale.split(",")]
        if a.fluxscale
        else [(float(v), 1.0) for v in a.qflux.split(",")]
    )
    for qbase, fs in runs:
        A0, B0, m0, E0 = fs * A00, fs * B00, fs * m00, fs * E00
        qf = qbase * fs
        qq = qbase * np.pi / a.flux
        psi = psi0 * np.exp(1j * qq * fs * chi)
        rho = a.kappa * qq * np.abs(psi) ** 2
        phi = (
            cg(lap, -(rho - rho.mean()), rtol=1e-10, maxiter=5000)[0]
            if a.kappa * qq != 0
            else np.zeros(2 * N)
        )
        E = E0 - D.T @ phi
        A = A0.copy()
        B = B0.copy()

        def deriv(psi, E, A, B):
            U = keep * np.exp(1j * qq * A)
            hop = np.conj(psi[ie]) * U * psi[io]
            Hpsi = -(Pe @ (U * psi[io]) + Po @ (np.conj(U) * psi[ie]))
            J = -2.0 * a.kappa * qq * hop.imag
            return -1j * Hpsi, CT @ (B - m0) - J, -E, -(C @ E)

        def energy(psi, E, A, B):
            U = keep * np.exp(1j * qq * A)
            return 0.5 * E @ E + 0.5 * (B - m0) @ (B - m0), a.kappa * (
                -2.0 * (np.conj(psi[ie]) * U * psi[io]).real.sum()
            )

        gauss0 = D @ E + rho
        f0, c0 = energy(psi, E, A, B)
        lost = 0.0
        dose = np.zeros(scr.sum())
        steps = int(a.t / dt)
        for s in range(steps):
            y = (psi, E, A, B)
            k1 = deriv(*y)
            k2 = deriv(*[v + 0.5 * dt * kk for v, kk in zip(y, k1)])
            k3 = deriv(*[v + 0.5 * dt * kk for v, kk in zip(y, k2)])
            k4 = deriv(*[v + dt * kk for v, kk in zip(y, k3)])
            psi, E, A, B = [
                v + dt / 6 * (x1 + 2 * x2 + 2 * x3 + x4)
                for v, x1, x2, x3, x4 in zip(y, k1, k2, k3, k4)
            ]
            fa, ca = energy(psi, E, A, B)
            psi = psi * np.exp(-gam * dt)
            E = E * db
            B = m0 + (B - m0) * dp
            fb, cb = energy(psi, E, A, B)
            lost += (fa + ca) - (fb + cb)
            dose += np.abs(psi[scr]) ** 2 * dt
            if (s + 1) % (steps // 3) == 0:
                f1, c1 = energy(psi, E, A, B)
                gerr = np.abs(D @ E + a.kappa * qq * np.abs(psi) ** 2 - gauss0)
                print(
                    f"    q*flux {qf:.1f}pi t {(s + 1) * dt:4.0f}: field {f1 - f0:+.3e} carrier {c1 - c0:+.3e} absorbed {lost:.3e} | ledger "
                    f"{(f1 + c1 + lost) - (f0 + c0):+.1e} | Gauss drift max {gerr.max():.1e} | carrier left {np.linalg.norm(psi) ** 2:.3f} | "
                    f"{time.time() - t0:.0f}s",
                    flush=True,
                )
        pats[qf] = dose[order] / dose.sum()
    base = pats[0.0]
    for qf, v in pats.items():
        print(
            f"  kappa {a.kappa}: q*flux {qf:.1f} pi vs 0: pattern difference {np.abs(v - base).sum():.4f}"
        )
    np.save(f"pats_kappa{a.kappa}.npy", np.array([pats[k] for k in pats]))


if __name__ == "__main__":
    main()
