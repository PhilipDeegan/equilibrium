import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import LinearNDInterpolator
from scipy.sparse.csgraph import breadth_first_order

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "14/jeans"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "12/07/receiver"))
from cube import geometry

DIRS = np.array(list(itertools.product((-1, 1), repeat=3)))


def coarse_vector(n, A0):
    C, bpos, ev, od, ppos = geometry(n)
    N = n**3
    iv = (
        lambda p: (
            (np.floor(p[:, 0]).astype(int) % n) * n + np.floor(p[:, 1]).astype(int) % n
        )
        * n
        + np.floor(p[:, 2]).astype(int) % n
    )
    ie, io = iv(ev + 0.25), N + iv(od)
    dvec = od - ev
    pos = np.concatenate(
        [
            np.stack(np.unravel_index(np.arange(N), (n, n, n)), 1).astype(float),
            np.stack(np.unravel_index(np.arange(N), (n, n, n)), 1) + 0.5,
        ]
    )
    a = np.zeros((2 * N, 3))
    for k in range(3):
        a[:, k] = 0.5 * (
            np.bincount(ie, A0 * dvec[:, k], 2 * N)
            + np.bincount(io, A0 * dvec[:, k], 2 * N)
        )
    return pos, a, ie, io, dvec


def lattice(lo, hi, h):
    shape = np.floor((hi - lo) / h).astype(int) + 1
    M = int(np.prod(shape))
    idx = np.stack(np.unravel_index(np.arange(M), shape), 1)
    pe = lo + h * idx
    po = pe + h / 2
    flat = lambda ijk: (ijk[:, 0] * shape[1] + ijk[:, 1]) * shape[2] + ijk[:, 2]
    bi, bo, bd = [], [], []
    for di, d in enumerate(DIRS):
        oj = idx + (d - 1) // 2
        ok = np.all((oj >= 0) & (oj < shape), axis=1)
        bi.append(np.nonzero(ok)[0])
        bo.append(M + flat(oj[ok]))
        bd.append(np.full(ok.sum(), di))
    return (
        shape,
        M,
        np.concatenate([pe, po]),
        np.concatenate(bi),
        np.concatenate(bo),
        np.concatenate(bd),
    )


def holonomy(lo, h, shape, M, Ab, bi, bd, start, legs):
    lut = -np.ones((M, 8), np.int64)
    lut[bi, bd] = np.arange(len(bi))
    cur = np.round((start - lo) / h).astype(int)
    flat = lambda c: (c[0] * shape[1] + c[1]) * shape[2] + c[2]
    tot = 0.0
    for net, count in legs:
        for _ in range(count):
            if net == "x+":
                pair = ((1, 1, 1), (1, -1, -1))
            elif net == "x-":
                pair = ((-1, -1, -1), (-1, 1, 1))
            elif net == "z+":
                pair = ((1, 1, 1), (-1, -1, 1))
            else:
                pair = ((-1, -1, -1), (1, 1, -1))
            d1, d2 = np.array(pair[0]), np.array(pair[1])
            tot += Ab[lut[flat(cur), int(np.nonzero((DIRS == d1).all(1))[0][0])]]
            oj = cur + (d1 - 1) // 2
            ev2 = oj + (d2 + 1) // 2
            tot -= Ab[lut[flat(ev2), int(np.nonzero((DIRS == -d2).all(1))[0][0])]]
            cur = ev2
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--A", default="A_torus.npy")
    ap.add_argument("--flux", type=float, default=27.2)
    ap.add_argument("--fluxscale", default="0,1,2")
    ap.add_argument("--ratio", type=int, default=3)
    ap.add_argument("--R0", type=float, default=10.0)
    ap.add_argument("--ra", type=float, default=3.0)
    ap.add_argument("--k", type=float, default=0.8)
    ap.add_argument("--width", type=float, default=3.5)
    ap.add_argument("--t", type=float, default=30.0)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--screen", type=float, default=12.0)
    a = ap.parse_args()
    n, h = a.n, 1.0 / a.ratio
    t0 = time.time()
    A0 = np.load(a.A)
    cpos, cvec, cie, cio, cdv = coarse_vector(n, A0)
    cen = n / 2
    lo = np.array([cen + a.R0 - 10, cen - 10, cen - 24])
    hi = np.array([cen + a.R0 + 10, cen + 10, cen + a.screen + 4])
    sel = np.all((cpos > lo - 2) & (cpos < hi + 2), axis=1)
    interp = LinearNDInterpolator(cpos[sel], cvec[sel])
    shape, M, pos, bi, bo, bd = lattice(lo, hi, h)
    bvec = DIRS[bd] * h / 2
    mid = pos[bi] + bvec / 2
    Ab = (interp(mid) * bvec).sum(1)
    Ab = np.nan_to_num(Ab)
    print(
        f"AB, carrier refined x{a.ratio} (fine BCC h {h:.3f}, {2 * M} sites, {len(bi)} bonds) in a box around its path; magnet stays coarse "
        f"(L0 n {n}); fine bond displacement = coarse vector field (site fits, linear interpolation) integrated along each fine bond | "
        f"{time.time() - t0:.0f}s",
        flush=True,
    )
    cl = holonomy(
        np.zeros(3),
        1.0,
        (n, n, n),
        n**3,
        A0,
        cie,
        np.array([int(np.nonzero((DIRS == np.sign(v * 2)).all(1))[0][0]) for v in cdv]),
        np.array([cen + a.R0 - 6, cen, cen - 6]),
        [("x+", 12), ("z+", 12), ("x-", 12), ("z-", 12)],
    )
    for half in (5, 6, 8):
        m = int(round(2 * half / h)) // 2
        fl = holonomy(
            lo,
            h,
            shape,
            M,
            Ab,
            bi,
            bd,
            np.array([cen + a.R0 - half, cen, cen - half]),
            [("x+", 2 * m), ("z+", 2 * m), ("x-", 2 * m), ("z-", 2 * m)],
        )
        print(
            f"  lattice holonomy around the tube, square half-side {half}: fine {fl:+.3f}"
            + (f" | coarse (same square, L0 bonds) {cl:+.3f}" if half == 6 else "")
        )
    fl0 = holonomy(
        lo,
        h,
        shape,
        M,
        Ab,
        bi,
        bd,
        np.array([cen + a.R0 - 9, cen, cen - 20]),
        [
            ("x+", 3 * a.ratio),
            ("z+", 3 * a.ratio),
            ("x-", 3 * a.ratio),
            ("z-", 3 * a.ratio),
        ],
    )
    print(f"  non-linking square (side 3, below the tube): fine {fl0:+.4f}", flush=True)
    q = pos - cen
    dtube = np.hypot(np.hypot(q[:, 0], q[:, 1]) - a.R0, q[:, 2])
    block = dtube < a.ra + 1.0
    keep = ~block[bi] & ~block[bo]
    bord = np.min(np.minimum(pos - lo, hi + h / 2 - pos), axis=1)
    gam = np.clip((2.5 - bord) / 2.5, 0, 1) ** 2 * 2.0
    x0 = np.array([cen + a.R0, cen, cen - 16])
    d = pos - x0
    psi0 = np.exp(
        -(d[:, 0] ** 2 + d[:, 1] ** 2) / (2 * (2 * a.width) ** 2)
        - d[:, 2] ** 2 / (2 * a.width**2)
        + 1j * a.k * pos[:, 2]
    )
    psi0[block | (pos[:, 2] > cen - a.ra - 3)] = 0
    psi0 /= np.linalg.norm(psi0)
    reg = ~block & (pos[:, 2] < cen - a.ra - 2)
    kr = keep & reg[bi] & reg[bo]
    G = sp.csr_matrix(
        (np.arange(1, kr.sum() + 1, dtype=float), (bi[kr], bo[kr])),
        shape=(2 * M, 2 * M),
    )
    G = (G + G.T).tocsr()
    bidx = np.nonzero(kr)[0]
    root = int(np.argmin(np.linalg.norm(pos - x0, axis=1)))
    order_, pred = breadth_first_order(
        G, root, directed=False, return_predecessors=True
    )
    chi = np.zeros(2 * M)
    for v in order_[1:]:
        u = pred[v]
        b = bidx[int(G[u, v]) - 1]
        chi[v] = chi[u] - Ab[b] if v >= M else chi[u] + Ab[b]
    tf = 1.0 / h**2
    dt = a.dt * h**2
    scr = (np.abs(pos[:, 1] - cen) < 0.75 * h * 1.5) & (
        np.abs(pos[:, 2] - (cen + a.screen)) < 0.75 * h * 1.5
    )
    xs = pos[scr, 0] - cen
    order = np.argsort(xs)
    print(
        f"  carrier: hop {tf:.0f} (same dispersion as coarse at long wavelength), dt {dt:.4f}, start gauge from a tree over "
        f"{len(order_)} sites | {time.time() - t0:.0f}s",
        flush=True,
    )
    q0 = np.pi / a.flux
    pats = {}
    for fs in [float(v) for v in a.fluxscale.split(",")]:
        U = np.where(keep, np.exp(1j * q0 * fs * Ab), 0)
        T = sp.csr_matrix((U, (bi, bo - M)), shape=(M, M))
        H = -tf * sp.bmat([[None, T], [T.conj().T, None]]).tocsr()
        L = (-1j * H - sp.diags(gam)).tocsr()
        psi = psi0 * np.exp(1j * q0 * fs * chi)
        dose = np.zeros(scr.sum())
        for s in range(int(a.t / dt)):
            k1 = L @ psi
            k2 = L @ (psi + 0.5 * dt * k1)
            k3 = L @ (psi + 0.5 * dt * k2)
            k4 = L @ (psi + dt * k3)
            psi = psi + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            dose += np.abs(psi[scr]) ** 2 * dt
        pats[fs] = dose[order] / dose.sum()
        xx = xs[order]
        cut = np.abs(xx - a.R0) <= 6
        prof = [
            pats[fs][cut & (np.abs(xx - x) < 0.5)].sum() * 1e3
            for x in np.arange(a.R0 - 6, a.R0 + 6.1, 1)
        ]
        print(
            f"  flux x{fs:.0f} (q*flux {fs:.0f} pi): dose by unit x {a.R0 - 6:.0f}..{a.R0 + 6:.0f}: "
            + " ".join(f"{v:.1f}" for v in prof)
            + f" | carrier left {np.linalg.norm(psi) ** 2:.3f} | {time.time() - t0:.0f}s",
            flush=True,
        )
    for fs, v in pats.items():
        print(
            f"  flux x{fs:.0f} vs 0: pattern difference {np.abs(v - pats[0.0]).sum():.4f}"
        )


if __name__ == "__main__":
    main()
