import argparse
import itertools
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, Voronoi

SHIFTS = np.array(list(itertools.product((-1, 0, 1), repeat=3)), float)


def cells(P, Lb):
    n = len(P)
    near = np.abs(P - Lb / 2) > Lb / 2 - 3.0 * (Lb**3 / n) ** (1 / 3)
    pts, idx = [P], [np.arange(n)]
    for s in SHIFTS:
        if not s.any():
            continue
        sel = np.all(near | (s == 0), axis=1) & np.all(
            (s == 0)
            | (
                (s > 0) & (P[:, :] < 3.0 * (Lb**3 / n) ** (1 / 3) + 0)
                | (s < 0) & (P > Lb - 3.0 * (Lb**3 / n) ** (1 / 3))
            ),
            axis=1,
        )
        pts.append(P[sel] + s * Lb)
        idx.append(np.flatnonzero(sel))
    X = np.concatenate(pts)
    vor = Voronoi(X)
    out = []
    for i in range(n):
        reg = vor.regions[vor.point_region[i]]
        if -1 in reg or not reg:
            raise RuntimeError("open cell; widen the halo")
        V = vor.vertices[reg] - P[i]
        hull = ConvexHull(V)
        tri = V[hull.simplices]
        a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
        vol = np.abs(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6
        cen = (vol[:, None] * (a + b + c) / 4).sum(0) / vol.sum()
        m2 = (
            vol
            / 10
            * (
                (a * a).sum(1)
                + (b * b).sum(1)
                + (c * c).sum(1)
                + (a * b).sum(1)
                + (a * c).sum(1)
                + (b * c).sum(1)
            )
        ).sum()
        eq = np.round(hull.equations, 6)
        nf = len({tuple(r) for r in eq})
        out.append((vol.sum(), cen, m2, nf))
    return out


def run(args):
    n, seed, iters, tag, outdir = args
    rng = np.random.default_rng(seed)
    Lb = n ** (1 / 3)
    P = rng.uniform(0, Lb, (n, 3))
    hist = []
    t0 = time.time()
    for it in range(iters + 1):
        cs = cells(P, Lb)
        vol = np.array([c[0] for c in cs])
        m2 = np.array([c[2] for c in cs])
        nf = np.array([c[3] for c in cs])
        G = m2.sum() / (3 * n * (Lb**3 / n) ** (5 / 3))
        cen = np.array([c[1] for c in cs])
        move = np.linalg.norm(cen, axis=1).mean() / (Lb**3 / n) ** (1 / 3)
        if it % max(1, iters // 10) == 0 or it == iters:
            hist.append(
                (
                    it,
                    G,
                    move,
                    (nf == 14).mean(),
                    (nf == 12).mean(),
                    vol.std() / vol.mean(),
                    np.bincount(nf, minlength=20),
                )
            )
        P = (P + cen) % Lb
    np.save(Path(outdir) / f"{tag}_n{n}_s{seed}.npy", P)
    return n, seed, hist, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", default="1024,864")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--out", default="states")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    jobs = [
        (int(n), s, a.iters, "lloyd", a.out)
        for n in a.ns.split(",")
        for s in range(a.seeds)
    ]
    print(
        f"lloyd: random points in a periodic cube (unit density), each generator moves to its Voronoi cell centroid (pressure mediation); "
        f"G = normalised second moment (BCC 0.078543, FCC 0.078745, SC 0.083333); faces 14 = Kelvin-like, 12 = rhombic-dodecahedron-like; "
        f"n 1024 = 2 x 8^3 (BCC fits), 864 = 4 x 6^3 (FCC fits); {a.iters} iterations",
        flush=True,
    )
    with Pool(a.procs) as p:
        for n, s, hist, dt in p.imap(run, jobs):
            print(f"\n  n {n} seed {s} ({dt:.0f}s)", flush=True)
            for it, G, mv, f14, f12, vs, hb in hist:
                top = ", ".join(
                    f"{k}:{v}"
                    for k, v in sorted(enumerate(hb), key=lambda kv: -kv[1])[:4]
                    if v
                )
                print(
                    f"    it {it:4d}: G {G:.6f} | centroid move {mv:.2e} | 14-faced {f14:.3f}, 12-faced {f12:.3f} | volume spread {vs:.3f} | faces {top}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
