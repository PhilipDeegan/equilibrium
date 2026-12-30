import argparse
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "14/jeans"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "12/07/receiver"))
from cube import geometry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--A", default="A_torus.npy")
    ap.add_argument("--flux", type=float, default=27.2)
    ap.add_argument("--qflux", default="0,0.5,1,1.5,2")
    ap.add_argument("--R0", type=float, default=10.0)
    ap.add_argument("--ra", type=float, default=3.0)
    ap.add_argument("--k", type=float, default=1.6)
    ap.add_argument("--width", type=float, default=3.5)
    ap.add_argument("--t", type=float, default=30.0)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--screen", type=float, default=8.0)
    a = ap.parse_args()
    n = a.n
    t0 = time.time()
    C, bpos, ev, od, ppos = geometry(n)
    Ab = np.load(a.A)
    iv = (
        lambda p: (
            (np.floor(p[:, 0]).astype(int) % n) * n + np.floor(p[:, 1]).astype(int) % n
        )
        * n
        + np.floor(p[:, 2]).astype(int) % n
    )
    ie, io = iv(ev + 0.25), iv(od)
    N = n**3
    pos = np.concatenate(
        [
            np.stack(np.unravel_index(np.arange(N), (n, n, n)), 1).astype(float),
            np.stack(np.unravel_index(np.arange(N), (n, n, n)), 1) + 0.5,
        ]
    )
    cen = n / 2
    q = pos - cen
    rho = np.hypot(q[:, 0], q[:, 1])
    dtube = np.hypot(rho - a.R0, q[:, 2])
    block = dtube < a.ra + 1.0
    bord = np.min(np.minimum(pos, n - 1 - pos), axis=1)
    gam = np.clip((8 - bord) / 8, 0, 1) ** 2 * 2.0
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
    keep = ~block[ie] & ~block[N + io]
    reg = ~block & (pos[:, 2] < cen - a.ra - 2)
    kr = keep & reg[ie] & reg[N + io]
    G = sp.csr_matrix(
        (np.arange(1, kr.sum() + 1, dtype=float), (ie[kr], N + io[kr])),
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
        chi[v] = chi[u] - Ab[b] if v >= N else chi[u] + Ab[b]
    res = Ab[kr] - (chi[ie[kr]] - chi[N + io[kr]])
    print(
        f"  start-region gauge: residual of A after removing the local gradient rms {np.sqrt((res**2).mean()):.1e} (A rms there {np.sqrt((Ab[kr]**2).mean()):.2f})",
        flush=True,
    )
    scr = (np.abs(pos[:, 1] - cen) < 0.75) & (
        np.abs(pos[:, 2] - (cen + a.screen)) < 0.75
    )
    xs = pos[scr, 0] - cen
    order = np.argsort(xs)
    print(
        f"AB with an imposed coarse carrier: BCC {n}^3 x2 sites, hop phase q*A on each bond (A from the toroid run, enclosed flux "
        f"{a.flux}); carrier blocked from the tube + 1 cell (never sees B); packet k {a.k} along z, passes both sides of the tube | "
        f"{time.time() - t0:.0f}s",
        flush=True,
    )
    pats = {}
    for qf in [float(v) for v in a.qflux.split(",")]:
        qq = qf * np.pi / a.flux
        T = sp.csr_matrix(
            (np.exp(1j * qq * Ab[keep]), (ie[keep], io[keep])), shape=(N, N)
        )
        H = -sp.bmat([[None, T], [T.conj().T, None]]).tocsr()
        L = (-1j * H - sp.diags(gam)).tocsr()
        psi = psi0 * np.exp(1j * qq * chi)
        dose = np.zeros(scr.sum())
        for s in range(int(a.t / a.dt)):
            k1 = L @ psi
            k2 = L @ (psi + 0.5 * a.dt * k1)
            k3 = L @ (psi + 0.5 * a.dt * k2)
            k4 = L @ (psi + a.dt * k3)
            psi = psi + a.dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            dose += np.abs(psi[scr]) ** 2 * a.dt
        pats[qf] = dose[order]
        pat = dose[order] / dose.sum()
        xx = xs[order]
        mid = (xx > a.R0 - a.ra - 2) & (xx < a.R0 + a.ra + 2)
        print(
            f"  q*flux = {qf:.1f} pi: shadow-region dose {pat[mid].sum():.4f} | pattern x {a.R0 - 6:.0f}..{a.R0 + 6:.0f}: "
            + " ".join(
                f"{v * 1e3:.1f}" for v in pat[(xx >= a.R0 - 6) & (xx <= a.R0 + 6)]
            )
            + f" | {time.time() - t0:.0f}s",
            flush=True,
        )
    base = pats[0.0] / pats[0.0].sum()
    for qf, v in pats.items():
        v = v / v.sum()
        print(
            f"  q*flux {qf:.1f} pi vs 0: pattern difference {np.abs(v - base).sum():.4f}"
        )


if __name__ == "__main__":
    main()
