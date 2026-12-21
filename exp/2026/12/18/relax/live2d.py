import argparse
import itertools
import time

import numpy as np
from scipy.spatial import Delaunay, Voronoi

SH = np.array(list(itertools.product((-1, 0, 1), repeat=2)), float)


def lloyd2d(n, iters, seed):
    rng = np.random.default_rng(seed)
    L = np.sqrt(n)
    P = rng.uniform(0, L, (n, 2))
    for _ in range(iters):
        X = np.concatenate([P + s * L for s in SH])
        vor = Voronoi(X)
        C = np.zeros_like(P)
        for i in range(n):
            V = vor.vertices[vor.regions[vor.point_region[4 * n + i]]]
            x, y = V[:, 0], V[:, 1]
            xs, ys = np.roll(x, -1), np.roll(y, -1)
            cr = x * ys - xs * y
            A = cr.sum() / 2
            C[i] = [((x + xs) * cr).sum() / (6 * A), ((y + ys) * cr).sum() / (6 * A)]
        P = C % L
    return P, L


def tri_lattice(m):
    P = np.array(
        [(i + 0.5 * (j % 2), j * np.sqrt(3) / 2) for j in range(m) for i in range(m)],
        float,
    )
    sc = np.sqrt(m * m / (m * m * np.sqrt(3) / 2))
    P[:, 1] *= 1
    Lx, Ly = m, m * np.sqrt(3) / 2
    return P, (Lx, Ly)


def mesh(P, Lx, Ly):
    n = len(P)
    sh = np.array(
        [(a * Lx, b * Ly) for a, b in itertools.product((-1, 0, 1), repeat=2)]
    )
    shi = np.array(list(itertools.product((-1, 0, 1), repeat=2)))
    X = np.concatenate([P + s for s in sh])
    oid = np.tile(np.arange(n), 9)
    off = np.repeat(shi, n, axis=0)
    dl = Delaunay(X)
    tris = {}
    for s in dl.simplices:
        if not any((off[v] == 0).all() for v in s):
            continue
        v = list(s)
        p = X[v]
        cr = (p[1, 0] - p[0, 0]) * (p[2, 1] - p[0, 1]) - (p[2, 0] - p[0, 0]) * (
            p[1, 1] - p[0, 1]
        )
        if cr < 0:
            v = [v[0], v[2], v[1]]
        i0 = min(range(3), key=lambda a: (oid[v[a]], tuple(off[v[a]])))
        v = v[i0:] + v[:i0]
        o0 = off[v[0]]
        k = (
            oid[v[0]],
            oid[v[1]],
            tuple(off[v[1]] - o0),
            oid[v[2]],
            tuple(off[v[2]] - o0),
        )
        rot = []
        for r in range(3):
            w = v[r:] + v[:r]
            o = off[w[0]]
            rot.append(tuple((oid[x], tuple(off[x] - o)) for x in w))
        tris[min(rot)] = None
    T = list(tris)
    tv = np.array([[a[0] for a in t] for t in T])
    toff = np.array([[np.array(a[1]) * (Lx, Ly) for a in t] for t in T])
    edges = {}
    trie = np.zeros((len(T), 3), int)
    tris_sign = np.zeros((len(T), 3))
    for f, t in enumerate(T):
        for j in range(3):
            a, b = t[j], t[(j + 1) % 3]
            da = np.array(a[1])
            db = np.array(b[1])
            k1 = (a[0], b[0], tuple(db - da))
            k2 = (b[0], a[0], tuple(da - db))
            if k2 in edges:
                trie[f, j], tris_sign[f, j] = edges[k2], -1
            else:
                if k1 not in edges:
                    edges[k1] = len(edges)
                trie[f, j], tris_sign[f, j] = edges[k1], 1
    E = list(edges)
    ev = np.array([[e[0], e[1]] for e in E])
    eoff = np.array([np.array(e[2]) * (Lx, Ly) for e in E])
    return tv, toff, trie, tris_sign, ev, eoff


class Live:
    def __init__(self, P, Lx, Ly, kA, kL, M):
        self.n = len(P)
        self.tv, self.toff, self.trie, self.tsg, self.ev, self.eoff = mesh(P, Lx, Ly)
        self.nf, self.ne = len(self.tv), len(self.ev)
        self.C = np.zeros((self.nf, self.ne))
        np.add.at(
            self.C,
            (np.repeat(np.arange(self.nf), 3), self.trie.ravel()),
            self.tsg.ravel(),
        )
        self.kA, self.kL, self.M = kA, kL, M
        self.X = P.copy()
        self.V = np.zeros_like(P)
        A, w, l = self.geom(self.X)[:3]
        self.A0, self.l0 = A.copy(), l.copy()

    def geom(self, X):
        p = X[self.tv] + self.toff
        u = p[:, [1, 2, 0]] - p
        cr = u[:, 0, 0] * (-u[:, 2, 1]) - u[:, 0, 1] * (-u[:, 2, 0])
        A = 0.5 * cr
        cots = np.zeros((self.nf, 3))
        for j in range(3):
            a = p[:, (j + 1) % 3] - p[:, j]
            b = p[:, (j + 2) % 3] - p[:, j]
            d = (a * b).sum(1)
            s = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
            cots[:, j] = d / s
        w = np.zeros(self.ne)
        for j in range(3):
            np.add.at(w, self.trie[:, (j + 1) % 3], 0.5 * cots[:, j])
        dv = X[self.ev[:, 1]] + self.eoff - X[self.ev[:, 0]]
        l = np.linalg.norm(dv, axis=1)
        return A, w, l, p, dv

    def forces(self, X, D, Phi):
        A, w, l, p, dv = self.geom(X)
        gA = self.kA * (A - self.A0) / self.A0 - 0.5 * Phi**2 / A**2
        gw = -0.5 * D**2 / w**2
        gl = self.kL * (l - self.l0)
        F = np.zeros_like(X)
        for j in range(3):
            pj, pk = p[:, (j + 1) % 3], p[:, (j + 2) % 3]
            dA = 0.5 * np.stack([pj[:, 1] - pk[:, 1], pk[:, 0] - pj[:, 0]], 1)
            np.add.at(F, self.tv[:, j], -gA[:, None] * dA)
        for j in range(3):
            i0, i1, i2 = j, (j + 1) % 3, (j + 2) % 3
            a = p[:, i1] - p[:, i0]
            b = p[:, i2] - p[:, i0]
            d = (a * b).sum(1)
            s = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
            dd = {i1: b, i2: a, i0: -(a + b)}
            ds = {
                i1: np.stack([b[:, 1], -b[:, 0]], 1),
                i2: np.stack([-a[:, 1], a[:, 0]], 1),
            }
            ds[i0] = -(ds[i1] + ds[i2])
            ge = 0.5 * gw[self.trie[:, i1]]
            for v in (i0, i1, i2):
                dc = (dd[v] * s[:, None] - d[:, None] * ds[v]) / s[:, None] ** 2
                np.add.at(F, self.tv[:, v], -ge[:, None] * dc)
        u = dv / l[:, None]
        np.add.at(F, self.ev[:, 0], gl[:, None] * u)
        np.add.at(F, self.ev[:, 1], -gl[:, None] * u)
        return F, A, w, l

    def energies(self, D, Phi):
        A, w, l = self.geom(self.X)[:3]
        W = 0.5 * (D**2 / w).sum() + 0.5 * (Phi**2 / A).sum()
        U = (
            0.5 * self.kA * ((A - self.A0) ** 2 / self.A0).sum()
            + 0.5 * self.kL * ((l - self.l0) ** 2).sum()
        )
        K = 0.5 * self.M * (self.V**2).sum() if np.isfinite(self.M) else 0.0
        return W, U, K, (w <= 0).sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="lloyd")
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--lloyd", type=int, default=200)
    ap.add_argument("--kA", type=float, default=1.0)
    ap.add_argument("--kL", type=float, default=1.0)
    ap.add_argument("--M", type=float, default=1.0)
    ap.add_argument("--amp", type=float, default=0.1)
    ap.add_argument("--lam", type=float, default=8.0)
    ap.add_argument("--wid", type=float, default=12.0)
    ap.add_argument("--dt", type=float, default=0.1)
    ap.add_argument("--t", type=float, default=200.0)
    ap.add_argument("--every", type=float, default=25.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--transits", type=float, default=0.0)
    a = ap.parse_args()
    t0 = time.time()
    if a.kind == "lloyd":
        P, L = lloyd2d(a.n, a.lloyd, a.seed)
        Lx = Ly = L
    else:
        m = int(round(np.sqrt(a.n)))
        P, (Lx, Ly) = tri_lattice(m)
        s = np.sqrt(a.n / (Lx * Ly))
        P, Lx, Ly = P / s, Lx / s, Ly / s
    frozen = a.M <= 0
    lv = Live(P, Lx, Ly, a.kA, a.kL, np.inf if frozen else a.M)
    A, w, l = lv.geom(lv.X)[:3]
    mid = lv.X[lv.ev[:, 0]] + 0.5 * (lv.X[lv.ev[:, 1]] + lv.eoff - lv.X[lv.ev[:, 0]])
    dv = lv.X[lv.ev[:, 1]] + lv.eoff - lv.X[lv.ev[:, 0]]
    k = 2 * np.pi / a.lam
    kx = np.array([1.0, 0.0])
    pol = np.array([0.0, 1.0])
    xc = Lx / 2
    g = np.exp(-((((mid[:, 0] - xc + Lx / 2) % Lx - Lx / 2) / a.wid) ** 2))
    D = (
        a.amp
        * w
        * (dv @ pol)
        / np.maximum(l, 1e-9) ** 0
        * g
        * np.cos(k * (mid[:, 0] - xc))
    )
    pc = (lv.X[lv.tv] + lv.toff).mean(1)
    gf = np.exp(-((((pc[:, 0] - xc + Lx / 2) % Lx - Lx / 2) / a.wid) ** 2))
    Phi = -a.amp * A * gf * np.cos(k * (pc[:, 0] - xc))
    D0, P0 = D.copy(), Phi.copy()
    nbin = int(round(Lx))

    def profile():
        A_, w_, l_ = lv.geom(lv.X)[:3]
        mid_ = (
            lv.X[lv.ev[:, 0]] + 0.5 * (lv.X[lv.ev[:, 1]] + lv.eoff - lv.X[lv.ev[:, 0]])
        )[:, 0] % Lx
        pc_ = (lv.X[lv.tv] + lv.toff).mean(1)[:, 0] % Lx
        h1 = np.histogram(mid_, bins=nbin, range=(0, Lx), weights=0.5 * D**2 / w_)[0]
        h2 = np.histogram(pc_, bins=nbin, range=(0, Lx), weights=0.5 * Phi**2 / A_)[0]
        return h1 + h2

    def shape(p, p0):
        best = max(range(nbin), key=lambda sh: (np.roll(p, sh) * p0).sum())
        q = np.roll(p, best)
        fid = (q * p0).sum() / np.sqrt((q * q).sum() * (p0 * p0).sum())
        xs = np.arange(nbin) + 0.5
        ang = np.exp(2j * np.pi * xs / nbin)
        c = np.angle((p * ang).sum()) / (2 * np.pi) * nbin
        d = ((xs - c + nbin / 2) % nbin) - nbin / 2
        wid = np.sqrt((p * d**2).sum() / p.sum())
        return fid, wid

    prof0 = profile()
    wid0 = shape(prof0, prof0)[1]
    W0, U0, K0, nb = lv.energies(D, Phi)
    Etot0 = W0 + U0 + K0
    print(
        f"live2d: {a.kind} n {lv.n}, {lv.ne} edges, {lv.nf} triangles, box {Lx:.2f}x{Ly:.2f}; arrangement = positions (mass {a.M if not frozen else 'inf (frozen)'}) with "
        f"area pressure kA {a.kA} + edge tension kL {a.kL} about the rest state; bond pattern D on edges / flux on triangles kept as counts when geometry moves; "
        f"wave lam {a.lam}, packet width {a.wid}, amp {a.amp}; dt {a.dt}; field energy {W0:.4e}; non-positive bond weights {nb}; packet energy {W0:.6e} per box height {Ly:.3f} | {time.time() - t0:.0f}s",
        flush=True,
    )
    if a.transits:
        a.t, a.every = a.transits * Lx, Lx
    steps = int(round(a.t / a.dt))
    ev_ = int(round(a.every / a.dt))
    for s in range(1, steps + 1):
        if not frozen:
            F, A, w, l = lv.forces(lv.X, D, Phi)
            lv.V += 0.5 * a.dt * F / a.M
            lv.X += 0.5 * a.dt * lv.V
            A, w, l = lv.geom(lv.X)[:3]
        Phi -= 0.5 * a.dt * (lv.C @ (D / w))
        D += a.dt * (lv.C.T @ (Phi / A))
        Phi -= 0.5 * a.dt * (lv.C @ (D / w))
        if not frozen:
            lv.X += 0.5 * a.dt * lv.V
            F, A, w, l = lv.forces(lv.X, D, Phi)
            lv.V += 0.5 * a.dt * F / a.M
        if s % ev_ == 0:
            W, U, K, nb = lv.energies(D, Phi)
            A, w, l = lv.geom(lv.X)[:3]
            ov = (D * D0 / w).sum() / (D0 * D0 / w).sum()
            dA = (A - lv.A0) / lv.A0
            fe = 0.5 * Phi**2 / A
            cor = np.corrcoef(dA, fe)[0, 1] if dA.std() > 0 else 0.0
            disp = np.sqrt(
                (
                    (
                        (lv.X - P + np.array([Lx, Ly]) / 2) % np.array([Lx, Ly])
                        - np.array([Lx, Ly]) / 2
                    )
                    ** 2
                ).sum(1)
            ).max()
            fid, wid = shape(profile(), prof0)
            print(
                f"  t {s * a.dt:7.1f}: shape {fid:.4f} width {wid / wid0:.4f} | field {W / Etot0:.6f} arrangement {U / Etot0:.2e} motion {K / Etot0:.2e} | total-1 {(W + U + K) / Etot0 - 1:+.2e} | "
                f"overlap with start {ov:+.4f} | area change vs field energy corr {cor:+.3f}, max area change {np.abs(dA).max():.2e}, max displacement {disp:.2e} | bad weights {nb} | {time.time() - t0:.0f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
