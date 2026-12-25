import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "20"))
from kelvinpair import LINKS, WSTAR
from kelvintok import KPair, rdiv, shift
from kelvintok import launch as klaunch
from siteceil import POLS

W = WSTAR[:, None, None, None]
LV = LINKS.astype(np.int64)


class KV(KPair):
    def __init__(self, n, L, Qd, rf, S=100, exact=False):
        super().__init__(n, "exact" if exact else "carry")
        dt = float if exact else np.int64
        self.V = [np.zeros((3,) + n, dtype=dt) for _ in range(2)]
        self.RV = [np.zeros((3,) + n, dtype=dt) for _ in range(2)]
        self.ns = [np.zeros(n, dtype=float if exact else np.int64) for _ in range(2)]
        self.Rs = [np.zeros((7,) + n) for _ in range(2)]
        self.L, self.Qd, self.S = L, Qd, S
        self.e0, self.rr = 4.0 * L, rf * 4.0 * L
        self.rest = self.lost = 0.0
        self.lost_disc = self.lost_round = self.lost_small = 0.0
        self.n_bad = self.n_imp = 0
        self.created = 0

    def F(self, p):
        out = []
        for s in range(2):
            f = np.zeros((3,) + self.n)
            for i in range(7):
                both = p[s][i].astype(float) + shift(
                    [p[0][i].astype(float), p[1][i].astype(float)], s, -LINKS[i]
                )
                f = (
                    f
                    + WSTAR[i]
                    * LINKS[i].astype(float)[:, None, None, None]
                    * both[None]
                )
            out.append(f)
        return out

    def proj(self, V):
        out = []
        for s in range(2):
            rows = []
            for i in range(7):
                Vt = [shift([V[0][c], V[1][c]], s, LINKS[i]) for c in range(3)]
                rows.append(sum(LV[i][c] * (V[s][c] + Vt[c]) for c in range(3)))
            out.append(np.stack(rows))
        return out

    def g(self, n):
        return np.where(n > 0, self.Qd / np.maximum(n, 1), 0.0)

    def Qsite(self, V, F, n):
        return self.g(n) * (V**2).sum(axis=0) + (V * F).sum(axis=0)

    def plink(self, p, h):
        return W * p**2 - p * h / 2

    def H(self):
        g = self.curlT(self.C)
        F = self.F(self.p)
        e = 0.0
        for s in range(2):
            e += float((self.C[s].astype(float) ** 2).sum())
            e += float(self.plink(self.p[s].astype(float), g[s].astype(float)).sum())
            e += float(self.Qsite(self.V[s] / self.S, F[s], self.ns[s]).sum())
        return e

    def books(self):
        return self.H() + self.rest + self.lost

    def kinetic(self):
        return sum(
            float((self.g(self.ns[s]) * ((self.V[s] / self.S) ** 2).sum(axis=0)).sum())
            for s in range(2)
        )

    def step(self):
        cp = self.curl(self.p)
        F = self.F(self.p)
        for s in range(2):
            q, self.Rc[s] = rdiv(-cp[s], 2, self.mode, self.Rc[s])
            self.C[s] = self.C[s] + q
            src = self.S * self.ns[s][None] * F[s]
            if self.mode != "exact":
                src = np.rint(src).astype(np.int64)
            dv, self.RV[s] = rdiv(src, self.Qd, self.mode, self.RV[s])
            self.V[s] = self.V[s] + dv
        g = self.curlT(self.C)
        pr = self.proj(self.V)
        for s in range(2):
            for i in range(7):
                wi = int(WSTAR[i])
                k, self.Rp[s][i] = rdiv(
                    self.S * g[s][i] - 2 * wi * pr[s][i],
                    4 * wi * self.S,
                    self.mode,
                    self.Rp[s][i],
                )
                self.p[s][i] = self.p[s][i] + 2 * k
        if self.mode != "exact":
            self.site_create()

    def site_create(self):
        g = self.curlT(self.C)
        q = [W * self.p[s].astype(float) ** 2 for s in range(2)]
        M2 = [q[s].sum(axis=0) for s in range(2)]
        for s in range(2):
            for i in range(7):
                M2[s] = M2[s] + shift([q[0][i], q[1][i]], s, -LINKS[i])
        Ms = [np.sqrt(M2[s] / 32) for s in range(2)]
        if not any((Ms[s] > self.L).any() for s in range(2)):
            return
        scs = [
            np.where(Ms[s] > self.L, self.L / np.maximum(Ms[s], 1), 1.0)
            for s in range(2)
        ]
        pc, rel = [], []
        for s in range(2):
            sc = np.stack(
                [np.minimum(scs[s], shift(scs, s, LINKS[i])) for i in range(7)]
            )
            xs = self.p[s] * sc + self.Rs[s]
            pcs = np.where(sc < 1, 2 * np.rint(xs / 2), self.p[s]).astype(np.int64)
            self.Rs[s] = np.where(sc < 1, xs - pcs, self.Rs[s])
            pc.append(pcs)
            rel.append(
                self.plink(self.p[s].astype(float), g[s].astype(float))
                - self.plink(pcs.astype(float), g[s].astype(float))
            )
        F0, F1 = self.F(self.p), self.F(pc)
        dF = [F0[s] - F1[s] for s in range(2)]
        for s in range(2):
            E = rel[s].sum(axis=0) / 2
            for i in range(7):
                E = E + shift([rel[0][i], rel[1][i]], s, -LINKS[i]) / 2
            V0 = self.V[s] / self.S
            n0 = self.ns[s]
            Q0 = self.Qsite(V0, F0[s], n0)
            act = (E != 0) | (np.abs(dF[s]).sum(axis=0) > 0)
            m = np.where(E > 0, np.maximum(1, np.floor(E / self.e0)), 0).astype(
                np.int64
            )
            m = np.where(act, m, 0)
            paid = np.minimum(self.rr * m, np.maximum(E, 0))
            n1 = n0 + m
            target = Q0 + E - paid
            V1 = np.where(n0[None] > 0, V0 * n1[None] / np.maximum(n0, 1)[None], 0.0)
            u = dF[s]
            un = np.sqrt((u**2).sum(axis=0))
            vn = np.sqrt((V0**2).sum(axis=0))
            u = np.where(
                un[None] > 0,
                u / np.where(un > 0, un, 1)[None],
                np.where(vn[None] > 0, V0 / np.where(vn > 0, vn, 1)[None], 0.0),
            )
            A = self.g(n1)
            B = 2 * A * (V1 * u).sum(axis=0) + (u * F1[s]).sum(axis=0)
            C0 = self.Qsite(V1, F1[s], n1) - target
            disc = B**2 - 4 * A * C0
            kap = np.where(
                A > 0,
                (-B + np.sqrt(np.maximum(disc, 0))) / (2 * np.where(A > 0, A, 1)),
                0.0,
            )
            Vn = V1 + kap[None] * u
            bad = act & (disc < 0) & (A > 0)
            if bad.any():
                Vs = -F1[s] / (2 * np.where(A > 0, A, 1))[None]
                dvec = Vs - V1
                A2 = A * (dvec**2).sum(axis=0)
                B2 = 2 * A * (V1 * dvec).sum(axis=0) + (dvec * F1[s]).sum(axis=0)
                disc2 = B2**2 - 4 * A2 * C0
                ok2 = A2 > 0
                k2 = np.where(
                    ok2,
                    (-B2 + np.sqrt(np.maximum(disc2, 0))) / (2 * np.where(ok2, A2, 1)),
                    0.0,
                )
                k1 = np.where(
                    ok2,
                    (-B2 - np.sqrt(np.maximum(disc2, 0))) / (2 * np.where(ok2, A2, 1)),
                    0.0,
                )
                kk = np.where(np.abs(k1) < np.abs(k2), k1, k2)
                kk = np.where(disc2 < 0, 1.0, kk)
                Vn = np.where(bad[None], V1 + kk[None] * dvec, Vn)
                self.n_bad += int(bad.sum())
                self.n_imp += int((bad & (disc2 < 0)).sum())
                disc = np.where(bad, disc2, disc)
            Vi = np.where(act[None], np.rint(self.S * Vn), self.V[s]).astype(np.int64)
            got = self.Qsite(Vi / self.S, F1[s], n1)
            exact = self.Qsite(Vn, F1[s], n1)
            self.lost_disc += float(
                np.where(act & (disc < 0), target - exact, 0.0).sum()
            )
            self.lost_round += float(np.where(act, exact - got, 0.0).sum())
            small = act & (n1 < 100)
            self.lost_small += float(np.where(small, target - got, 0.0).sum())
            self.lost += float(np.where(act, target - got, 0.0).sum())
            self.rest += float(paid.sum())
            self.created += int(m.sum())
            self.V[s] = Vi
            self.ns[s] = n1
        self.p = pc


def check():
    n = (256, 1, 1)
    P = KV(n, 1e18, 10**6, 0.0, S=1, exact=True)
    x0 = 256.0
    klaunch(
        P,
        lambda x: 100.0
        * np.exp(-((x - x0) ** 2) / (2 * 16.0**2))
        * np.cos(2 * np.pi * (x - x0) / 32),
        POLS["yz"],
        1.0,
    )
    P.ns = [np.full(n, 1000.0) for _ in range(2)]
    h0 = P.H()
    for _ in range(2000):
        P.step()
    print(
        f"sitevec check: float, fixed pairs n 1000 per site, Qd 1e6: H drift {P.H() / h0 - 1:.1e} over 2000 steps, current "
        f"share {P.kinetic() / h0:.3f}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--fs", default="0.8")
    ap.add_argument("--rfs", default="0,0.5")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--Qd", type=int, default=10**7)
    ap.add_argument("--lam", type=float, default=32.0)
    a = ap.parse_args()
    if a.check:
        check()
        return
    nx, x0 = 1024, 700.0
    X = [2 * np.arange(nx) + s for s in range(2)]
    prof = (
        lambda xx: 1.3e5
        * (32 / a.lam)
        * np.exp(-((xx - x0) ** 2) / (2 * (2 * a.lam) ** 2))
        * np.cos(2 * np.pi * (xx - x0) / a.lam)
    )

    def run(L, rf, pol, steps):
        P = KV((nx, 1, 1), L, a.Qd, rf)
        klaunch(P, prof, pol, 1.0)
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

    P, *_ = run(1e18, 0.0, POLS["y"], 100)
    q = [W * P.p[s].astype(float) ** 2 for s in range(2)]
    pk = 0.0
    for s in range(2):
        m2 = q[s].sum(axis=0)
        for i in range(7):
            m2 = m2 + shift([q[0][i], q[1][i]], s, -LINKS[i])
        pk = max(pk, float(np.sqrt(m2 / 32).max()))
    free = {k: run(1e18, 0.0, v, a.n)[2:] for k, v in POLS.items()}
    print(
        f"sitevec: Kelvin, pairs and their current at SITES (current = 3-vector V per site; links feel l.(V_a + V_b), V driven "
        f"by the site field sum over 14 links w l p; invariant term (Qd/n)|V|^2 + V.F). Site ceiling, pairs m = max(1, "
        f"floor(E/e0)) per site, new current along the removed field, one scalar solved per site (exact). lam {a.lam}, site "
        f"peak {pk:.0f}, {a.n} steps, Qd {a.Qd}, S 100",
        flush=True,
    )
    for f in [float(v) for v in a.fs.split(",")]:
        for rf in [float(v) for v in a.rfs.split(",")]:
            res = []
            for pn, pol in POLS.items():
                P, B0, r, l = run(f * pk, rf, pol, a.n)
                res.append(
                    f"pol {pn}: light {r / free[pn][0]:.3f}/{l / free[pn][1]:.3f} pairs {P.created:.3e} books "
                    f"{P.books() / B0:.5f} current {P.kinetic() / B0:.3f} rest {P.rest / B0:.3f} lost {P.lost / B0:.0e}"
                )
            print(f"  f {f:g} rf {rf:g}: " + " | ".join(res), flush=True)


if __name__ == "__main__":
    main()
