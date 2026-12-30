import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit, prange

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reps"))
from reps import C_of, cycles, graph

REPS = {
    "sc": (
        [b for b in itertools.product((0, 1), repeat=3)],
        [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)],
    ),
    "bcc": ([(0, 0, 0), (1, 1, 1)], [h for h in itertools.product((-1, 1), repeat=3)]),
    "fcc": (
        [(0, 0, 0), (1, 1, 0), (1, 0, 1), (0, 1, 1)],
        [
            v
            for v in itertools.product((-1, 0, 1), repeat=3)
            if sum(abs(x) for x in v) == 2
        ],
    ),
}


def tables(rep):
    basis, nbs = REPS[rep]
    V, half = graph(nbs)
    half = [np.rint(h).astype(int) for h in half]
    faces = []
    for L in (3, 4):
        faces = cycles(V, L)
        if faces:
            break
    faces = [[np.rint(s).astype(int) for s in f] for f in faces]
    bidx = {tuple(b): i for i, b in enumerate(basis)}

    def edge(p, s):
        for e, h in enumerate(half):
            if (s == h).all():
                q, sg = p, 1
                break
            if (s == -h).all():
                q, sg, e = p + s, -1, e
                break
        c = np.floor_divide(q, 2)
        return bidx[tuple(q - 2 * c)], e, c, sg

    nb, nE, nF, L = len(basis), len(half), len(faces), len(faces[0])
    LT = np.zeros((nb, nF, L, 6), np.int64)
    inc = {}
    for b in range(nb):
        for f, steps in enumerate(faces):
            p = np.array(basis[b])
            for j, s in enumerate(steps):
                bb, e, c, sg = edge(p, s)
                LT[b, f, j] = (bb, e, c[0], c[1], c[2], sg)
                inc.setdefault((bb, e), []).append((b, f, -c[0], -c[1], -c[2], sg))
                p = p + s
    K = max(len(v) for v in inc.values())
    GT = np.zeros((nb, nE, K, 6), np.int64)
    for (bb, e), lst in inc.items():
        for k, row in enumerate(lst):
            GT[bb, e, k] = row
    rho = len(basis) / 8
    S_hh = sum(np.outer(h, h) for h in half)
    S_AA = np.zeros((3, 3))
    for steps in faces:
        p = [np.zeros(3)]
        for s in steps[:-1]:
            p.append(p[-1] + s)
        A = 0.5 * sum(np.cross(p[i], p[(i + 1) % L]) for i in range(L))
        S_AA += np.outer(A, A)
    c0 = np.sqrt(np.trace(S_AA) / np.trace(S_hh))
    ks = np.array(list(itertools.product(np.linspace(-np.pi, np.pi, 13), repeat=3)))
    wmax = max(
        np.sqrt(
            np.linalg.eigvalsh(
                C_of(
                    k,
                    [h.astype(float) for h in half],
                    [[s.astype(float) for s in f] for f in faces],
                )
                .conj()
                .T
                @ C_of(
                    k,
                    [h.astype(float) for h in half],
                    [[s.astype(float) for s in f] for f in faces],
                )
            ).max()
        )
        for k in ks
    )
    return basis, half, LT, GT, rho, c0, wmax, S_hh


@njit(parallel=True, cache=True)
def upd_B(B, E, LT, dt):
    nb, nF, nx, ny, nz = B.shape
    L = LT.shape[2]
    for x in prange(nx):
        for y in range(ny):
            for z in range(nz):
                for b in range(nb):
                    for f in range(nF):
                        s = 0.0
                        for j in range(L):
                            r = LT[b, f, j]
                            s += (
                                r[5]
                                * E[
                                    r[0],
                                    r[1],
                                    (x + r[2]) % nx,
                                    (y + r[3]) % ny,
                                    (z + r[4]) % nz,
                                ]
                            )
                        B[b, f, x, y, z] -= dt * s


@njit(parallel=True, cache=True)
def upd_E(E, B, GT, mask, dt):
    nb, nE, nx, ny, nz = E.shape
    K = GT.shape[2]
    for x in prange(nx):
        for y in range(ny):
            for z in range(nz):
                for b in range(nb):
                    for e in range(nE):
                        if not mask[b, e, x, y, z]:
                            continue
                        s = 0.0
                        for k in range(K):
                            r = GT[b, e, k]
                            if r[5] != 0:
                                s += (
                                    r[5]
                                    * B[
                                        r[0],
                                        r[1],
                                        (x + r[2]) % nx,
                                        (y + r[3]) % ny,
                                        (z + r[4]) % nz,
                                    ]
                                )
                        E[b, e, x, y, z] += dt * s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", default="sc")
    ap.add_argument("--h", type=float, default=2.0)
    ap.add_argument("--R", type=float, default=100.0)
    ap.add_argument("--H", type=float, default=500.0)
    ap.add_argument("--lam", type=float, default=16.0)
    ap.add_argument("--w0", type=float, default=25.0)
    ap.add_argument("--sz", type=float, default=40.0)
    ap.add_argument("--pol", type=float, default=30.0)
    ap.add_argument("--transits", type=int, default=1)
    ap.add_argument("--dtype", default="float64")
    ap.add_argument("--cfl", type=float, default=0.9)
    ap.add_argument("--out", default="")
    ap.add_argument("--plane", type=int, default=0)
    ap.add_argument("--maxsteps", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    dty = np.dtype(a.dtype)
    basis, half, LT, GT, rho, c0, wmax, S_hh = tables(a.rep)
    nb, nE, nF = len(basis), len(half), LT.shape[1]
    u = a.h * rho ** (1 / 3)
    nz = int(round(a.H / (2 * u)))
    H = nz * 2 * u
    nxy = 2 if a.plane else int(np.ceil((2 * a.R + 6 * a.h) / (2 * u)))
    steps = int(np.ceil(a.transits * H / (a.cfl * 2 / wmax * u * c0)))
    dt = a.transits * H / (steps * u * c0)
    tphys = dt * u * c0
    cen = nxy * u
    mask = np.zeros((nb, nE, nxy, nxy, nz), np.bool_)
    E = np.zeros((nb, nE, nxy, nxy, nz), dty)
    I = np.indices((nxy, nxy, nz)).transpose(1, 2, 3, 0) * 2
    ep = np.array([np.cos(np.radians(a.pol)), np.sin(np.radians(a.pol)), 0.0])
    k = 2 * np.pi / a.lam
    zc = H / 2
    for b in range(nb):
        for e, hv in enumerate(half):
            m = (I + np.array(basis[b]) + hv / 2) * u
            r = np.hypot(m[..., 0] - cen, m[..., 1] - cen)
            p0 = (I + np.array(basis[b])) * u
            p1 = p0 + hv * u
            mask[b, e] = (
                True
                if a.plane
                else (np.hypot(p0[..., 0] - cen, p0[..., 1] - cen) < a.R)
                & (np.hypot(p1[..., 0] - cen, p1[..., 1] - cen) < a.R)
            )
            if a.plane:
                r = 0 * r
            zz = m[..., 2] - zc
            env = np.exp(-((r / a.w0) ** 2) - (zz / a.sz) ** 2)
            dadz = env * (-k * np.sin(k * zz) - 2 * zz / a.sz**2 * np.cos(k * zz))
            E[b, e] = (np.dot(hv * u, ep) * dadz * mask[b, e]).astype(dty)
    E0 = E.copy()
    B = np.zeros((nb, nF, nxy, nxy, nz), dty)
    upd_B(B, E, LT, dty.type(0.5 * dt))
    n0 = float((E0.astype(np.float64) ** 2).sum())

    def energy():
        Bn = B.copy()
        upd_B(Bn, E, LT, dty.type(-dt))
        return 0.5 * float((E.astype(np.float64) ** 2).sum()) + 0.5 * float(
            (B.astype(np.float64) * Bn.astype(np.float64)).sum()
        )

    def zcent(F):
        w = (F.astype(np.float64) ** 2).sum(axis=(0, 1, 2, 3))
        ang = 2 * np.pi * (np.arange(nz) * 2 * u) / H
        return float(np.angle((w * np.exp(1j * ang)).sum()) / (2 * np.pi) * H) % H, w

    def pol(F):
        Fx = sum(F[:, e].astype(np.float64) * half[e][0] for e in range(nE))
        Fy = sum(F[:, e].astype(np.float64) * half[e][1] for e in range(nE))
        S0 = (Fx**2 + Fy**2).sum()
        S1 = (Fx**2 - Fy**2).sum() / S0
        S2 = 2 * (Fx * Fy).sum() / S0
        return np.degrees(0.5 * np.arctan2(S2, S1)), np.sqrt(
            max(0.0, 1 - S1**2 - S2**2)
        )

    W0 = energy()
    z0, _ = zcent(E0)
    p0 = pol(E0)
    print(
        f"wave: rep {a.rep}, {nb} sites x ({nE} bonds, {nF} loops) per cell; h {a.h} (site spacing at equal density), grid unit {u:.4f} phys; "
        f"box {nxy}x{nxy}x{nz} cells = {nb * nxy * nxy * nz:.3e} sites, {"plane wave (periodic cross-section)" if a.plane else f"cylinder R {a.R}"}, H {H:.2f} periodic; c0 {c0:.4f} grid, wmax {wmax:.3f}, dt {dt:.4f} "
        f"(= {tphys:.4f} phys), {steps} steps = {a.transits} transit(s); lam {a.lam} (lam/h {a.lam / a.h:.1f}), w0 {a.w0}, sz {a.sz}, pol {a.pol} deg; {a.dtype} | setup {time.time() - t0:.0f}s",
        flush=True,
    )
    every = max(1, steps // 8)
    run = min(steps, a.maxsteps) if a.maxsteps else steps
    for s in range(1, run + 1):
        upd_E(E, B, GT, mask, dty.type(dt))
        upd_B(B, E, LT, dty.type(dt))
        if s % every == 0 or s == run:
            print(
                f"  step {s}/{steps}: energy/E0 {energy() / W0:.8f} | {time.time() - t0:.0f}s",
                flush=True,
            )
    if run < steps:
        print(f"TIMING {run} steps in {time.time() - t0:.0f}s total", flush=True)
        return
    z1, w = zcent(E)
    ov = float((E.astype(np.float64) * E0).sum()) / n0
    p1 = pol(E)
    tt = steps * tphys
    dz = ((z1 - z0 - tt + H / 2) % H) - H / 2
    print(
        f"RESULT rep {a.rep} h {a.h} {a.dtype}: time {tt:.3f} (transit {H:.3f}) | overlap with start {ov:+.6f} | centroid lag {dz:+.4f} phys "
        f"({dz / a.lam:+.5f} lam) | pol angle {p0[0]:.4f} -> {p1[0]:.4f} deg, ellipticity {p0[1]:.2e} -> {p1[1]:.2e} | energy/E0 {energy() / W0:.8f} | {time.time() - t0:.0f}s",
        flush=True,
    )
    if a.out:
        np.savez_compressed(a.out, prof=w, dz=dz, ov=ov)


if __name__ == "__main__":
    main()
