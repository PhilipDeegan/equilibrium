import argparse

import numpy as np
from ehlat import curl
from kelvinpair import LINKS
from kelvintok import launch as klaunch
from kelvintok import shift
from kpairs import KP, W
from pairs2 import P2


def even_toward_zero(x):
    return (2 * np.trunc(x / 2)).astype(np.int64)


class CS(P2):
    def __init__(self, sh, L, Qd, r, site):
        super().__init__(sh, 10**15 if site else max(1, int(L)), Qd, r, 0, 0, 100)
        self.L, self.site = L, site

    def create(self, d, g):
        if not self.site:
            return P2.create(self, d, g)
        if d != 0:
            return
        from ehlat import curlT

        G = curlT(self.C)
        M = np.sqrt(sum(self.p[k].astype(float) ** 2 for k in range(3)))
        sc = np.where(M > self.L, self.L / np.maximum(M, 1), 1.0)
        for k in range(3):
            pc = even_toward_zero(self.p[k] * sc)
            over = pc != self.p[k]
            if over.any():
                self.make(k, G[k], over, pc[over].astype(float))

    def make(self, d, g, over, pc):
        pn = self.p[d][over].astype(float)
        h = g[over].astype(float)
        n0 = self.n[d][over]
        J0 = self.J[d][over] / self.S
        T = self.hp(pn, h, J0) + self.a(n0) * J0**2
        m = (np.abs(pn - pc) // 2).astype(np.int64)
        if self.r > 0:
            rel = self.hp(pn, h, J0) - self.hp(pc, h, J0)
            m = np.minimum(m, np.floor(np.maximum(rel, 0) / self.r).astype(np.int64))
        paid = self.r * m
        n1 = n0 + m
        pc = np.where(n1 == 0, pn, pc)
        a1 = self.a(n1)
        sg = np.sign(pn - pc + (pn == pc))
        D = pc**2 - a1 * (pc**2 - pc * h / 2 - (T - paid))
        J1 = np.where(
            n1 > 0, (pc + sg * np.sqrt(np.maximum(D, 0))) / np.where(a1 > 0, a1, 1), 0.0
        )
        Ji = np.rint(self.S * J1).astype(np.int64)
        self.p[d][over] = pc.astype(np.int64)
        self.n[d][over] = n1
        self.J[d][over] = Ji
        self.lost += float(
            (T - paid - (self.hp(pc, h, Ji / self.S) + a1 * (Ji / self.S) ** 2)).sum()
        )
        self.rest += float(paid.sum())
        self.created += int(m.sum())


class KS(KP):
    def __init__(self, n, L, Qd, r, site, lim):
        super().__init__(n, 10**15 if site else max(1, lim // 2), Qd, r)
        self.L, self.site = L, site

    def step(self):
        if not self.site:
            return KP.step(self)
        lim, self.lim = self.lim, 10**18
        KP.step(self)
        self.lim = lim
        g = self.curlT(self.C)
        q = [W * self.p[s].astype(float) ** 2 for s in range(2)]
        M2 = [q[s].sum(axis=0) for s in range(2)]
        for s in range(2):
            for i in range(7):
                M2[s] = M2[s] + shift([q[0][i], q[1][i]], s, -LINKS[i])
        scs = [
            np.where(
                np.sqrt(M2[s] / 32) > self.L,
                self.L / np.maximum(np.sqrt(M2[s] / 32), 1),
                1.0,
            )
            for s in range(2)
        ]
        for s in range(2):
            sc = np.stack(
                [np.minimum(scs[s], shift(scs, s, LINKS[i])) for i in range(7)]
            )
            pc = even_toward_zero(self.p[s] * sc)
            over = pc != self.p[s]
            if over.any():
                self.make(s, g[s], over, pc[over].astype(float))

    def make(self, s, g, over, pc):
        w = np.broadcast_to(W, self.p[s].shape)[over]
        idx = np.broadcast_to(np.arange(7)[:, None, None, None], self.p[s].shape)[over]
        pn = self.p[s][over].astype(float)
        h = g[over].astype(float)
        n0 = self.nn[s][over]
        J0 = self.J[s][over] / self.S
        T = self.link(w, pn, h, J0, n0)
        m = (np.abs(pn - pc) // 2).astype(np.int64)
        if self.r > 0:
            rel = T - self.link(w, pc, h, J0, n0)
            m = np.minimum(
                m, np.floor(np.maximum(rel, 0) / (self.r * w)).astype(np.int64)
            )
        paid = self.r * w * m
        n1 = n0 + m
        pc = np.where(n1 == 0, pn, pc)
        a1 = self.a(n1)
        sg = np.sign(pn - pc + (pn == pc))
        D = pc**2 - a1 * (w * pc**2 - pc * h / 2 - (T - paid))
        J1 = np.where(
            n1 > 0,
            (-pc + sg * np.sqrt(np.maximum(D, 0))) / np.where(a1 > 0, a1, 1),
            0.0,
        )
        Ji = np.rint(self.S * J1).astype(np.int64)
        self.p[s][over] = pc.astype(np.int64)
        self.nn[s][over] = n1
        self.J[s][over] = Ji
        self.lost += float((T - paid - self.link(w, pc, h, Ji / self.S, n1)).sum())
        self.rest += float(paid.sum())
        self.created += int(m.sum())
        np.add.at(self.per, idx, m)


def claunch(F, sh, pol, amp, x0):
    x = np.arange(sh[0], dtype=float)
    a = (
        amp
        * np.exp(-((x - x0) ** 2) / (2 * 64.0**2))
        * np.cos(2 * np.pi * (x - x0) / 32)
    )
    A = [
        np.broadcast_to(np.rint(a * pol[k])[:, None, None], sh).astype(np.int64).copy()
        for k in range(3)
    ]
    c = curl(A)
    F.C = [F.C[d] + c[d] for d in range(3)]


POLS = {"y": np.array([0, 1.0, 0]), "yz": np.array([0, 1.0, 1.0]) / np.sqrt(2)}


def cubic(a, fs):
    sh, x0 = (2048, 2, 2), 700
    x = np.arange(sh[0])

    def run(F, pol, n):
        claunch(F, sh, pol, 2.0e5, x0)
        B0 = F.books()
        for _ in range(n):
            F.step()
        e = sum(F.p[k].astype(float) ** 2 for k in range(3)).sum(axis=(1, 2))
        return F, B0, e[x > x0 + 20].sum(), e[x < x0 - 20].sum()

    F, *_ = run(CS(sh, 1e18, a.Qd, 0.0, True), POLS["y"], 200)
    pk_link = float(np.abs(F.p[1]).max())
    pk_site = float(np.sqrt(sum(F.p[k].astype(float) ** 2 for k in range(3))).max())
    free = {k: run(CS(sh, 1e18, a.Qd, 0.0, True), v, a.n)[2:] for k, v in POLS.items()}
    print(
        f"siteceil cubic: free peaks pol y link {pk_link:.0f} site {pk_site:.0f}; link ceiling = f x link peak, site ceiling "
        f"|p_site| = sqrt(px^2+py^2+pz^2) (forward links of a cell) <= f x site peak, excess scaled off all three links "
        f"proportionally; {a.n} steps, Qd {a.Qd}, S 100, rf {a.rf}",
        flush=True,
    )
    for f in fs:
        for kind in ("link", "site"):
            res = []
            for pn, pol in POLS.items():
                L = f * (pk_site if kind == "site" else pk_link / 2)
                F, B0, r, l = run(
                    CS(sh, L, a.Qd, a.rf * 4 * f * pk_link, kind == "site"), pol, a.n
                )
                res.append(
                    f"pol {pn}: light {r / free[pn][0]:.3f}/{l / free[pn][1]:.3f} pairs {F.created:.2e} books "
                    f"{F.books() / B0:.5f} current {F.kinetic() / B0:.3f} rest {F.rest / B0:.3f}"
                )
            print(f"  f {f:g} {kind}: " + " | ".join(res), flush=True)


def kelvin(a, fs):
    nx, x0 = 1024, 700.0
    n = (nx, 1, 1)
    X = [2 * np.arange(nx) + s for s in range(2)]

    def run(P, pol, steps):
        klaunch(
            P,
            lambda x: 1.3e5
            * np.exp(-((x - x0) ** 2) / (2 * 64.0**2))
            * np.cos(2 * np.pi * (x - x0) / 32),
            pol,
            1.0,
        )
        B0 = P.books()
        for _ in range(steps):
            P.step()
        d = [(W * P.p[s].astype(float) ** 2).sum(axis=(0, 2, 3)) for s in range(2)]
        r = sum(d[s][X[s] > x0 + 20].sum() for s in range(2))
        l = sum(d[s][X[s] < x0 - 20].sum() for s in range(2))
        return P, B0, r, l

    P, *_ = run(KS(n, 1e18, a.Qd, 0.0, True, 0), POLS["y"], 100)
    pk_link = max(int(np.abs(P.p[s][5]).max()) for s in range(2))
    pk_site = max(
        float(np.sqrt((W * P.p[s].astype(float) ** 2).sum(axis=0) / 16).max())
        for s in range(2)
    )
    free = {
        k: run(KS(n, 1e18, a.Qd, 0.0, True, 0), v, a.n)[2:] for k, v in POLS.items()
    }
    print(
        f"siteceil Kelvin: free peaks pol y square link {pk_link} site {pk_site:.0f}; site magnitude sqrt(sum over the 14 links touching the site w p^2 / 32) "
        f"(isotropic: sum w l l^T = 16 I), each link scaled by the smaller factor of its two end sites; {a.n} steps",
        flush=True,
    )
    for f in fs:
        for kind in ("link", "site"):
            res = []
            for pn, pol in POLS.items():
                lim = int(f * pk_link)
                P, B0, r, l = run(
                    KS(n, f * pk_site, a.Qd, a.rf * 4 * lim, kind == "site", lim),
                    pol,
                    a.n,
                )
                res.append(
                    f"pol {pn}: light {r / free[pn][0]:.3f}/{l / free[pn][1]:.3f} pairs {P.created:.2e} (hex "
                    f"{P.per[:4].sum():.1e} sq {P.per[4:].sum():.1e}) books {P.books() / B0:.5f} current "
                    f"{P.kinetic() / B0:.3f} rest {P.rest / B0:.3f}"
                )
            print(f"  f {f:g} {kind}: " + " | ".join(res), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lattice")
    ap.add_argument("--fs", default="1.2,0.8,0.4")
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--Qd", type=int, default=10**7)
    ap.add_argument("--rf", type=float, default=0.0)
    a = ap.parse_args()
    fs = [float(v) for v in a.fs.split(",")]
    (cubic if a.lattice == "cubic" else kelvin)(a, fs)


if __name__ == "__main__":
    main()
