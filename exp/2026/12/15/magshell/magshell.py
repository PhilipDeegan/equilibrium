import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "14/jeans"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "12/07/receiver"))
from bloch import HEX, cells
from cube import geometry


def area(p):
    a, b, c, d = p
    H = np.array(HEX, float)
    pts = [np.zeros(3), H[a] / 2, (H[a] - H[b]) / 2, (H[a] - H[b] + H[c]) / 2]
    return 0.5 * sum(np.cross(pts[i], pts[(i + 1) % 4]) for i in range(4))


def aharonov_bohm(a, B, Apot, A, nc, ppos, ev, od, cen, R0, ra, mat):
    amag = np.repeat(np.linalg.norm(A, axis=1), nc)
    Bs = B / amag
    q = ppos - cen
    rho = np.hypot(q[:, 0], q[:, 1])
    dtube = np.hypot(rho - R0, q[:, 2])
    print(
        f"  |B| per unit area: inside tube {np.abs(Bs[dtube < ra - 1]).mean():.4f} | shells outside the tube surface: "
        + " ".join(
            f"{d0:.0f}-{d0 + 1:.0f}:{np.abs(Bs[(dtube >= ra + d0) & (dtube < ra + d0 + 1)]).mean():.1e}"
            for d0 in (0, 1, 2, 3, 5, 8)
        )
    )
    nrm = np.repeat(A / np.linalg.norm(A, axis=1)[:, None], nc, axis=0)
    from scipy.spatial import cKDTree as KD

    lt = KD(ppos)
    flux = 0.0
    hgrid = 0.5
    for u in np.arange(-ra, ra + 1e-9, hgrid):
        for v in np.arange(-ra, ra + 1e-9, hgrid):
            if u * u + v * v < ra * ra:
                idx = lt.query_ball_point(np.array([cen + R0 + u, cen, cen + v]), 1.2)
                flux += np.linalg.lstsq(nrm[idx], Bs[idx], rcond=None)[0][1] * hgrid**2
    bv = od - ev
    mid = (od + ev) / 2
    from scipy.spatial import cKDTree

    tree = cKDTree(mid)

    def circ(c0, e1, e2, rad, N=96):
        tot = 0.0
        amax = 0.0
        bmax = 0.0
        btree = cKDTree(ppos)
        for k in range(N):
            th = 2 * np.pi * k / N
            pt = c0 + rad * (np.cos(th) * e1 + np.sin(th) * e2)
            tg = (-np.sin(th) * e1 + np.cos(th) * e2) * rad * 2 * np.pi / N
            idx = tree.query_ball_point(pt, 1.3)
            av = np.linalg.lstsq(bv[idx], Apot[idx], rcond=None)[0]
            tot += av @ tg
            amax = max(amax, np.linalg.norm(av))
            bmax = max(bmax, np.abs(Bs[btree.query_ball_point(pt, 1.0)]).max())
        return tot, amax, bmax

    c = np.full(3, cen)
    X, Y, Z = np.eye(3)
    paths = [
        ("links the tube (circle r 6 around it)", c + R0 * X, X, Z, 6.0),
        ("links the tube, wider (r 9)", c + R0 * X, X, Z, 9.0),
        (
            "does not link (circle r 2 beside the tube)",
            c + R0 * X + (ra + 4) * Z,
            X,
            Z,
            2.0,
        ),
        ("does not link (around the z axis, r 17)", c, X, Y, R0 + ra + 4),
    ]
    print(f"  flux in the tube ~ {flux:.3f} (mean B x pi a^2)")
    for name, c0, e1, e2, rad in paths:
        tot, amax, bmax = circ(c0, e1, e2, rad)
        print(
            f"  path {name}: circulation of A {tot:+.3f} (/flux {tot / flux:+.2f}) | max |A| on path {amax:.3f} | max |B| on path {bmax:.1e}"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--box", type=float, default=24.0)
    ap.add_argument("--wall", type=float, default=3.0)
    ap.add_argument("--solid", action="store_true")
    ap.add_argument("--bar", default="")
    ap.add_argument("--mu", type=float, default=1.0)
    ap.add_argument("--torus", default="")
    ap.add_argument("--saveA", default="")
    ap.add_argument("--M", type=float, default=1.0)
    ap.add_argument("--ramp", type=float, default=60.0)
    ap.add_argument("--t", type=float, default=240.0)
    ap.add_argument("--sponge", type=float, default=8.0)
    ap.add_argument("--dt", type=float, default=0.25)
    a = ap.parse_args()
    n, dt = a.n, a.dt
    t0 = time.time()
    C, bpos, ev, od, ppos = geometry(n)
    CT = C.T.tocsr()
    nc = n**3
    A = np.array([area(p) for p in cells()])
    Az = np.repeat(A[:, 2], nc)
    cen = n / 2
    dch = np.max(np.abs(ppos - cen), axis=1)
    outer, inner = a.box / 2, a.box / 2 - a.wall
    if a.torus:
        R0, ra = (float(v) for v in a.torus.split(","))
        q = ppos - cen
        rho = np.hypot(q[:, 0], q[:, 1])
        mat = np.hypot(rho - R0, q[:, 2]) < ra
        phi = np.stack([-q[:, 1], q[:, 0], 0 * rho], 1) / np.maximum(rho, 1e-9)[:, None]
        Avec = np.concatenate([np.tile(A[i], (nc, 1)) for i in range(len(A))])
        m0 = np.where(mat, a.M * (Avec * phi).sum(1), 0.0)
    elif a.bar:
        hx, hy, hz = (float(v) / 2 for v in a.bar.split(","))
        dd = np.abs(ppos - cen)
        mat = (dd[:, 0] < hx) & (dd[:, 1] < hy) & (dd[:, 2] < hz)
        a.solid = True
    else:
        mat = (dch < outer) if a.solid else ((dch < outer) & (dch >= inner))
    if not a.torus:
        m0 = np.where(mat, a.M * Az, 0.0)
    w = np.where(mat, 1.0, 1.0 / a.mu)
    Apot = np.zeros(C.shape[1])
    dist = lambda p: np.min(np.minimum(p, n - p), axis=1)
    db = np.exp(-0.5 * np.clip((a.sponge - dist(bpos)) / a.sponge, 0, 1) ** 2 * dt)
    dp = np.exp(-0.5 * np.clip((a.sponge - dist(ppos)) / a.sponge, 0, 1) ** 2 * dt)
    E = np.zeros(C.shape[1])
    B = np.zeros(C.shape[0])
    print(
        f"magshell: box {n}^3, sponge {a.sponge}; {('TORUS R0,a ' + a.torus) if a.torus else ('BAR ' + a.bar) if a.bar else ('SOLID magnetised cube' if a.solid else 'hollow magnetised box')} side {a.box}, wall "
        f"{a.wall} ({mat.sum()} loops carry M {a.M} along z), ramp {a.ramp}, t {a.t}, outside medium mu {a.mu} | setup {time.time() - t0:.0f}s",
        flush=True,
    )
    for s in range(int(a.t / dt)):
        r = min(1.0, s * dt / a.ramp)
        r = r * r * (3 - 2 * r)
        B -= dt * (C @ E)
        B *= dp
        E += dt * (CT @ (w * B - r * m0))
        E *= db
        Apot -= dt * E
        if (s + 1) % int(40 / dt) == 0:
            print(
                f"  t {(s + 1) * dt:5.0f}: field energy bonds {0.5 * E @ E:.4f} loops {0.5 * B @ B:.4f} (ramp {r:.2f}) | {time.time() - t0:.0f}s",
                flush=True,
            )
    if a.saveA:
        np.save(a.saveA, Apot)
        np.save(a.saveA.replace(".npy", "_B.npy"), B)
        np.save(a.saveA.replace(".npy", "_m.npy"), m0)
        np.save(a.saveA.replace(".npy", "_E.npy"), E)
    if a.torus:
        aharonov_bohm(a, B, Apot, A, nc, ppos, ev, od, cen, R0, ra, mat)
        return
    Bz = B * Az / np.maximum(Az * Az, 1e-12)
    Bz = np.where(np.abs(Az) > 1e-9, Bz, np.nan)
    line = (
        (np.abs(ppos[:, 1] - cen) < 1.0)
        & (np.abs(ppos[:, 2] - cen) < 1.0)
        & np.isfinite(Bz)
    )
    x = ppos[line, 0] - cen
    bins = np.arange(0, n / 2 - a.sponge + 0.1, 1.0)
    prof = [
        np.nanmean(Bz[line][(np.abs(x) >= bins[i]) & (np.abs(x) < bins[i + 1])])
        for i in range(len(bins) - 1)
    ]
    print(
        "  Bz along x through the centre (|x| bins of 1): "
        + " ".join(f"{bins[i]:.0f}:{prof[i]:+.3f}" for i in range(len(prof)))
    )
    linez = (
        (np.abs(ppos[:, 0] - cen) < 1.0)
        & (np.abs(ppos[:, 1] - cen) < 1.0)
        & np.isfinite(Bz)
    )
    zz = ppos[linez, 2] - cen
    profz = [
        np.nanmean(Bz[linez][(np.abs(zz) >= bins[i]) & (np.abs(zz) < bins[i + 1])])
        for i in range(len(bins) - 1)
    ]
    print(
        "  Bz along z (the magnetisation axis) through the centre: "
        + " ".join(f"{bins[i]:.0f}:{profz[i]:+.3f}" for i in range(len(profz)))
    )
    eB = 0.5 * B * B
    shell = lambda lo_, hi_: eB[(dch >= lo_) & (dch < hi_)].sum()
    print(
        f"  loop energy: cavity (|x|<{inner - 1:.0f}) {shell(0, inner - 1):.4f} | wall {shell(inner, outer):.4f} | outside {outer + 1:.0f}-{n / 2 - a.sponge:.0f}: "
        f"{shell(outer + 1, n / 2 - a.sponge):.4f}"
    )
    rr = np.arange(outer + 1, n / 2 - a.sponge, 1.0)
    dens = [eB[(dch >= r0) & (dch < r0 + 1)].mean() for r0 in rr]
    sl = np.polyfit(np.log(rr + 0.5), np.log(dens), 1)[0]
    print(
        "  outside loop-energy density by shell: "
        + " ".join(f"{r0:.0f}:{d:.2e}" for r0, d in zip(rr, dens))
        + f" | log-slope {sl:.2f} (dipole -6)"
    )


if __name__ == "__main__":
    main()
