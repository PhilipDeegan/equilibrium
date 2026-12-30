import argparse
import itertools
import time

import numpy as np
from scipy.spatial import Delaunay

SHIFTS = np.array(list(itertools.product((-1, 0, 1), repeat=3)))


def circum(T):
    a = T[:, 0]
    B = T[:, 1:] - a[:, None]
    rhs = 0.5 * (B**2).sum(2)
    det = np.linalg.det(B)
    ok = np.abs(det) > 1e-10
    out = T.mean(1).copy()
    out[ok] = a[ok] + np.linalg.solve(B[ok], rhs[ok][..., None])[..., 0]
    return out


def build(P, Lb):
    n = len(P)
    X = np.concatenate([P + s * Lb for s in SHIFTS])
    oid = np.tile(np.arange(n), len(SHIFTS))
    off = np.repeat(SHIFTS, n, axis=0)
    dl = Delaunay(X)
    S = dl.simplices
    cc = circum(X[S])
    core = (np.abs(X[S].mean(1) - Lb / 2) < Lb / 2 + 2.5).all(1)

    def key(vs):
        ids = [(int(oid[v]), tuple(off[v])) for v in vs]
        best = None
        for i0 in range(len(ids)):
            o0 = np.array(ids[i0][1])
            k = tuple(sorted((i, tuple(np.array(o) - o0)) for i, o in ids))
            if best is None or k < best:
                best = k
        return best

    edges, tris = {}, {}
    etets, tri_tets = {}, {}
    for t in np.flatnonzero(core):
        vs = S[t]
        for a, b in itertools.combinations(range(4), 2):
            e = (vs[a], vs[b])
            if off[e[0]].any() and off[e[1]].any():
                continue
            k = key(e)
            if k not in edges:
                edges[k] = e
            if tuple(sorted(e)) == tuple(sorted(edges[k])):
                etets.setdefault(k, []).append(t)
        for c in itertools.combinations(range(4), 3):
            f = tuple(vs[list(c)])
            if all(off[v].any() for v in f):
                continue
            k = key(f)
            if k not in tris:
                tris[k] = f
            if tuple(sorted(f)) == tuple(sorted(tris[k])):
                tri_tets.setdefault(k, []).append(t)
    ek = list(edges)
    eidx = {k: i for i, k in enumerate(ek)}
    mid = np.array([X[list(edges[k])].mean(0) for k in ek])
    lvec = np.array([X[edges[k][1]] - X[edges[k][0]] for k in ek])
    llen = np.linalg.norm(lvec, axis=1)
    star1 = np.zeros(len(ek))
    for i, k in enumerate(ek):
        ts = etets.get(k, [])
        u = lvec[i] / llen[i]
        m = mid[i]
        C = cc[ts] - m
        ref = np.cross(u, [1.0, 0, 0]) if abs(u[0]) < 0.9 else np.cross(u, [0, 1.0, 0])
        ref /= np.linalg.norm(ref)
        ref2 = np.cross(u, ref)
        ang = np.arctan2(C @ ref2, C @ ref)
        o = np.argsort(ang)
        Cs = C[o]
        A = 0.5 * sum(np.cross(Cs[j], Cs[(j + 1) % len(Cs)]) for j in range(len(Cs)))
        star1[i] = (A @ u) / llen[i]
    tk = list(tris)
    star2 = np.zeros(len(tk))
    Crow, Ccol, Cval = [], [], []
    for r, k in enumerate(tk):
        f = tris[k]
        p = X[list(f)]
        nv = np.cross(p[1] - p[0], p[2] - p[0])
        area = 0.5 * np.linalg.norm(nv)
        nh = nv / (2 * area)
        ts = tri_tets.get(k, [])
        if len(ts) == 2:
            side = [(X[S[t]].mean(0) - p[0]) @ nh for t in ts]
            cpos, cneg = (
                (cc[ts[0]], cc[ts[1]]) if side[0] > 0 else (cc[ts[1]], cc[ts[0]])
            )
            star2[r] = ((cpos - cneg) @ nh) / area
        for j in range(3):
            a, b = f[j], f[(j + 1) % 3]
            kk = key((a, b))
            i = eidx[kk]
            e0 = edges[kk][0]
            sg = (
                1 if (oid[a] == oid[e0] and (np.allclose(X[b] - X[a], lvec[i]))) else -1
            )
            Crow.append(r)
            Ccol.append(i)
            Cval.append(sg)
    C = np.zeros((len(tk), len(ek)))
    C[Crow, Ccol] = Cval
    return mid, lvec, star1, star2, C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="")
    ap.add_argument("--perfect", default="")
    ap.add_argument("--m", type=int, default=6)
    ap.add_argument("--mmax", type=int, default=3)
    a = ap.parse_args()
    t0 = time.time()
    if a.perfect:
        basis = {
            "bcc": [(0, 0, 0), (0.5, 0.5, 0.5)],
            "fcc": [(0, 0, 0), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)],
        }[a.perfect]
        P = (
            np.array(
                [
                    np.array(c) + b
                    for c in itertools.product(range(a.m), repeat=3)
                    for b in basis
                ],
                float,
            )
            + 0.13
        )
        P += np.random.default_rng(0).normal(0, 1e-6, P.shape)
        n = len(P)
        P *= n ** (1 / 3) / a.m
        label = f"perfect {a.perfect}"
    else:
        P = np.load(a.state)
        n = len(P)
        label = a.state
    Lb = n ** (1 / 3)
    P %= Lb
    mid, lvec, s1, s2, C = build(P, Lb)
    nE, nT = len(s1), len(s2)
    neg1, neg2 = (s1 <= 0).sum(), (s2 < 0).sum()
    s1c = np.maximum(s1, 1e-9)
    D = 1 / np.sqrt(s1c)
    M = (D[:, None] * C.T) @ (s2[:, None] * C * D[None, :])
    w2, V = np.linalg.eigh(M)
    w = np.sqrt(np.maximum(w2, 0))
    print(
        f"spectrum: {label}, n {n}, {nE} bonds ({nE / n:.2f}/site), {nT} triangles; dual weights: bonds {neg1} non-positive, triangles {neg2} negative; "
        f"curl.grad check skipped; static modes {(w < 1e-6).sum()} | {time.time() - t0:.0f}s",
        flush=True,
    )
    seen = set()
    rows = []
    for mv in itertools.product(range(-a.mmax, a.mmax + 1), repeat=3):
        mv = np.array(mv)
        if not mv.any():
            continue
        canon = tuple(sorted(np.abs(mv)))
        if canon in seen:
            continue
        seen.add(canon)
        k = 2 * np.pi * mv / Lb
        kn = np.linalg.norm(k)
        u = k / kn
        p1 = np.cross(u, [1.0, 0, 0]) if abs(u[0]) < 0.9 else np.cross(u, [0, 1.0, 0])
        p1 /= np.linalg.norm(p1)
        p2 = np.cross(u, p1)
        res = []
        for p in (p1, p2):
            f = (lvec @ p) * np.exp(1j * mid @ k) * np.sqrt(s1c)
            f /= np.linalg.norm(f)
            c = V.T @ f
            wt = np.abs(c) ** 2
            tot = wt.sum()
            sel = w > 1e-6
            ws, wts = w[sel], wt[sel] / wt[sel].sum()
            o = np.argsort(ws)
            cum = np.cumsum(wts[o])
            med = ws[o][np.searchsorted(cum, 0.5)]
            win = np.abs(ws - med) < 0.1 * med
            share = wts[win].sum()
            wm = (wts[win] * ws[win]).sum() / share
            sd = np.sqrt((wts[win] * (ws[win] - wm) ** 2).sum() / share)
            peak = share
            res.append((wm, sd, wt[~sel].sum() / tot, peak))
        rows.append((kn, canon, res))
    rows.sort()
    c0 = None
    for kn, canon, res in rows:
        wm = np.mean([r[0] for r in res])
        if c0 is None:
            c0 = wm / kn
        print(
            f"  m {tuple(int(x) for x in canon)} kh {kn:.3f}: omega/(c0 k) - 1 {wm / (c0 * kn) - 1:+.4f} | pol split {(res[1][0] - res[0][0]) / wm:+.4f} | width/omega in window {np.mean([r[1] for r in res]) / wm:.4f} | "
            f"static share {np.mean([r[2] for r in res]):.4f} | coherent share (+-10 %) {np.mean([r[3] for r in res]):.3f} | c(k) {wm / kn:.4f}",
            flush=True,
        )
    print(f"  c0 (lowest k) {c0:.4f} | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
