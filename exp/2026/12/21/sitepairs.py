import argparse

import numpy as np
from ehlat import curlT
from kelvinpair import LINKS
from kelvintok import launch as klaunch
from kelvintok import shift
from kpairs import KP, W
from pairs2 import P2
from siteceil import POLS, claunch


def pick(p, D, a, sign_p, Jref):
    sq = np.sqrt(np.maximum(D, 0))
    aa = np.where(a > 0, a, 1)
    r1, r2 = (sign_p * p + sq) / aa, (sign_p * p - sq) / aa
    J = np.where(np.abs(r1 - Jref) <= np.abs(r2 - Jref), r1, r2)
    return np.where(a > 0, J, 0.0)


class CP(P2):
    def __init__(self, sh, L, Qd, rf):
        super().__init__(sh, 10**15, 2 * Qd, 0.0, 0, 0, 100)
        self.L, self.e0, self.rr = L, 4.0 * L, rf * 4.0 * L
        self.ns = np.zeros(sh, dtype=np.int64)
        self.Rs = [np.zeros(sh) for _ in range(3)]

    def create(self, d, g):
        if d == 0:
            self.site_create()

    def site_create(self):
        G = curlT(self.C)
        M = np.sqrt(sum(self.p[k].astype(float) ** 2 for k in range(3)))
        sc = np.where(M > self.L, self.L / np.maximum(M, 1), 1.0)
        pc = []
        for k in range(3):
            f = np.minimum(sc, np.roll(sc, -1, axis=k))
            xk = self.p[k] * f + self.Rs[k]
            ck = np.where(f < 1, 2 * np.rint(xk / 2), self.p[k]).astype(np.int64)
            self.Rs[k] = np.where(f < 1, xk - ck, self.Rs[k])
            pc.append(ck)
        old = [
            self.hp(self.p[k].astype(float), G[k].astype(float), self.J[k] / self.S)
            + self.a(self.n[k]) * (self.J[k] / self.S) ** 2
            for k in range(3)
        ]
        rel = [
            old[k]
            - self.hp(pc[k].astype(float), G[k].astype(float), self.J[k] / self.S)
            - self.a(self.n[k]) * (self.J[k] / self.S) ** 2
            for k in range(3)
        ]
        E = sum(rel[k] / 2 + np.roll(rel[k], 1, axis=k) / 2 for k in range(3))
        if not (E > 0).any():
            return
        m = np.floor(np.maximum(E, 0) / self.e0).astype(np.int64)
        paid = self.rr * m
        frac = np.where(E > 0, paid / np.where(E > 0, E, 1), 0.0)
        self.ns = self.ns + m
        for k in range(3):
            nl = self.ns + np.roll(self.ns, -1, axis=k)
            share = (frac + np.roll(frac, -1, axis=k)) / 2 * rel[k]
            aff = (pc[k] != self.p[k]) | (nl != self.n[k])
            if not aff.any():
                continue
            p1 = pc[k][aff].astype(float)
            h = G[k][aff].astype(float)
            T = old[k][aff] - share[aff]
            n1 = nl[aff]
            a1 = self.a(n1)
            J0 = self.J[k][aff] / self.S
            ex = (self.p[k][aff] - pc[k][aff]).astype(float)
            Jref = np.where(
                self.n[k][aff] > 0,
                J0 * n1 / np.maximum(self.n[k][aff], 1),
                np.sign(ex) * 1e30,
            )
            D = p1**2 - a1 * (p1**2 - p1 * h / 2 - T)
            Jn = pick(p1, D, a1, 1.0, Jref)
            Ji = np.rint(self.S * Jn).astype(np.int64)
            self.p[k][aff] = pc[k][aff]
            self.n[k][aff] = n1
            self.J[k][aff] = Ji
            self.lost += float(
                (T - (self.hp(p1, h, Ji / self.S) + a1 * (Ji / self.S) ** 2)).sum()
            )
            self.rest += float(share[aff].sum())
        self.created += int(m.sum())


class KPs(KP):
    def __init__(self, n, L, Qd, rf, pw=False):
        super().__init__(n, 10**15, 2 * Qd, 0.0, pw=pw)
        self.L, self.e0, self.rr = L, 4.0 * L, rf * 4.0 * L
        self.ns = [np.zeros(n, dtype=np.int64) for _ in range(2)]
        self.Rs = [np.zeros((7,) + n) for _ in range(2)]

    def step(self):
        KP.step(self)
        self.site_create()

    def site_create(self):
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
        pc, old, rel = [], [], []
        for s in range(2):
            sc = np.stack(
                [np.minimum(scs[s], shift(scs, s, LINKS[i])) for i in range(7)]
            )
            xs = self.p[s] * sc + self.Rs[s]
            pcs = np.where(sc < 1, 2 * np.rint(xs / 2), self.p[s]).astype(np.int64)
            self.Rs[s] = np.where(sc < 1, xs - pcs, self.Rs[s])
            J = self.J[s] / self.S
            o = self.link(W, self.p[s].astype(float), g[s].astype(float), J, self.nn[s])
            pc.append(pcs)
            old.append(o)
            rel.append(
                o - self.link(W, pcs.astype(float), g[s].astype(float), J, self.nn[s])
            )
        E = []
        for s in range(2):
            e = rel[s].sum(axis=0) / 2
            for i in range(7):
                e = e + shift([rel[0][i], rel[1][i]], s, -LINKS[i]) / 2
            E.append(e)
        if not any((e > 0).any() for e in E):
            return
        m = [np.floor(np.maximum(E[s], 0) / self.e0).astype(np.int64) for s in range(2)]
        frac = [
            np.where(E[s] > 0, self.rr * m[s] / np.where(E[s] > 0, E[s], 1), 0.0)
            for s in range(2)
        ]
        self.ns = [self.ns[s] + m[s] for s in range(2)]
        for s in range(2):
            nl = np.stack([self.ns[s] + shift(self.ns, s, LINKS[i]) for i in range(7)])
            fr = np.stack([(frac[s] + shift(frac, s, LINKS[i])) / 2 for i in range(7)])
            share = fr * rel[s]
            aff = (pc[s] != self.p[s]) | (nl != self.nn[s])
            if not aff.any():
                continue
            w = np.broadcast_to(W, self.p[s].shape)[aff]
            idx = np.broadcast_to(np.arange(7)[:, None, None, None], self.p[s].shape)[
                aff
            ]
            p1 = pc[s][aff].astype(float)
            h = g[s][aff].astype(float)
            T = old[s][aff] - share[aff]
            n1 = nl[aff]
            a1 = self.a(n1, w)
            n0 = self.nn[s][aff]
            J0 = self.J[s][aff] / self.S
            ex = (self.p[s][aff] - pc[s][aff]).astype(float)
            Jref = np.where(n0 > 0, J0 * n1 / np.maximum(n0, 1), np.sign(ex) * 1e30)
            D = p1**2 - a1 * (w * p1**2 - p1 * h / 2 - T)
            Jn = pick(p1, D, a1, -1.0, Jref)
            Ji = np.rint(self.S * Jn).astype(np.int64)
            self.p[s][aff] = pc[s][aff]
            self.nn[s][aff] = n1
            self.J[s][aff] = Ji
            self.lost += float((T - self.link(w, p1, h, Ji / self.S, n1)).sum())
            self.rest += float(share[aff].sum())
            np.add.at(self.per, idx, np.maximum(n1 - n0, 0))
        self.created += int(sum(int(m[s].sum()) for s in range(2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lattice")
    ap.add_argument("--fs", default="0.8")
    ap.add_argument("--rfs", default="0,0.5")
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--Qd", type=int, default=10**7)
    ap.add_argument("--lam", type=float, default=32.0)
    ap.add_argument("--T", type=int, default=1)
    ap.add_argument("--pw", action="store_true")
    ap.add_argument("--sig", type=float, default=64.0)
    a = ap.parse_args()
    if a.lattice == "cubic":
        sh, x0 = (2048, 2, 2), 700
        x = np.arange(sh[0])

        def run(L, rf, pol, steps):
            F = CP(sh, L, a.Qd, rf)
            claunch(F, sh, pol, 2.0e5, x0)
            B0 = F.books()
            for _ in range(steps):
                F.step()
            e = sum(F.p[k].astype(float) ** 2 for k in range(3)).sum(axis=(1, 2))
            return F, B0, e[x > x0 + 20].sum(), e[x < x0 - 20].sum()

    else:
        nx, x0 = 1024, 700.0
        X = [2 * np.arange(nx) + s for s in range(2)]

        def run(L, rf, pol, steps):
            P = KPs((nx, a.T, a.T), L, a.Qd, rf, a.pw)
            klaunch(
                P,
                lambda xx: 1.3e5
                * (32 / a.lam)
                * np.exp(-((xx - x0) ** 2) / (2 * a.sig**2))
                * np.cos(2 * np.pi * (xx - x0) / a.lam),
                pol,
                1.0,
            )
            B0 = P.books()
            for _ in range(steps):
                P.step()
            d = [(W * P.p[s].astype(float) ** 2).sum(axis=(0, 2, 3)) for s in range(2)]
            return (
                P,
                B0,
                sum(d[s][X[s] > x0 + 20].sum() for s in range(2)),
                sum(d[s][X[s] < x0 - 20].sum() for s in range(2)),
            )

    F, *_ = run(1e18, 0.0, POLS["y"], 100)
    if a.lattice == "cubic":
        pk = float(np.sqrt(sum(F.p[k].astype(float) ** 2 for k in range(3))).max())
    else:
        pk = max(
            float(np.sqrt((W * F.p[s].astype(float) ** 2).sum(axis=0) / 16).max())
            for s in range(2)
        )
    free = {k: run(1e18, 0.0, v, a.n)[2:] for k, v in POLS.items()}
    print(
        f"sitepairs {a.lattice}: site ceiling as siteceil.py; pairs counted PER SITE = floor(site energy released / e0), "
        f"e0 = 4L (link releases split half to each end site); scaled push rounded to even with a carried per-link residue (unbiased); rest rf x e0 per pair; link plasma uses the mean pair count "
        f"of its end sites (stored as sum, Qd doubled); released energy minus rest returned to the affected links' current "
        f"(exact solve); Kelvin plasma weighted by link weight (J += n w p / Qd) if pw: {getattr(a, 'pw', False)}. Site peak {pk:.0f}, {a.n} steps, Qd {a.Qd}, S 100",
        flush=True,
    )
    for f in [float(v) for v in a.fs.split(",")]:
        for rf in [float(v) for v in a.rfs.split(",")]:
            res = []
            for pn, pol in POLS.items():
                F, B0, r, l = run(f * pk, rf, pol, a.n)
                res.append(
                    f"pol {pn}: light {r / free[pn][0]:.3f}/{l / free[pn][1]:.3f} pairs {F.created:.3e} books "
                    f"{F.books() / B0:.5f} current {F.kinetic() / B0:.3f} rest {F.rest / B0:.3f} lost {F.lost / B0:.0e}"
                )
            print(f"  f {f:g} rf {rf:g}: " + " | ".join(res), flush=True)


if __name__ == "__main__":
    main()
