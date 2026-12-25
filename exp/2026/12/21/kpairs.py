import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "20"))
from kelvinpair import WSTAR
from kelvintok import KPair, launch, rdiv

W = WSTAR[:, None, None, None]


class KP(KPair):
    def __init__(self, n, N, Qd, r, S=100, exact=False, pw=False):
        super().__init__(n, "exact" if exact else "carry")
        self.pw = pw
        dt = float if exact else np.int64
        z = lambda: [np.zeros((7,) + n, dtype=dt) for _ in range(2)]
        self.J, self.nn, self.RJ = (
            z(),
            [np.zeros((7,) + n, dtype=np.int64) for _ in range(2)],
            z(),
        )
        self.lim, self.Qd, self.r, self.S = 2 * N, Qd, r, S
        self.rest = self.lost = 0.0
        self.created = 0
        self.per = np.zeros(7)

    def a(self, n, w=1.0):
        q = 2.0 * self.Qd / (w if self.pw else 1.0)
        return np.where(n > 0, q / np.maximum(n, 1), 0.0)

    def link(self, w, p, h, J, n):
        return w * p**2 - p * h / 2 + 2 * J * p + self.a(n, w) * J**2

    def H(self):
        g = self.curlT(self.C)
        e = 0.0
        for s in range(2):
            e += float((self.C[s].astype(float) ** 2).sum())
            e += float(
                self.link(
                    W,
                    self.p[s].astype(float),
                    g[s].astype(float),
                    self.J[s] / self.S,
                    self.nn[s],
                ).sum()
            )
        return e

    def books(self):
        return self.H() + self.rest + self.lost

    def kinetic(self):
        return sum(
            float((self.a(self.nn[s], W) * (self.J[s] / self.S) ** 2).sum())
            for s in range(2)
        )

    def step(self):
        cp = self.curl(self.p)
        for s in range(2):
            q, self.Rc[s] = rdiv(-cp[s], 2, self.mode, self.Rc[s])
            self.C[s] = self.C[s] + q
            wf = WSTAR.astype(np.int64)[:, None, None, None] if self.pw else 1
            dj, self.RJ[s] = rdiv(
                self.S * wf * self.nn[s] * self.p[s], self.Qd, self.mode, self.RJ[s]
            )
            self.J[s] = self.J[s] + dj
        g = self.curlT(self.C)
        for s in range(2):
            for i in range(7):
                den = int(4 * WSTAR[i]) * self.S
                k, self.Rp[s][i] = rdiv(
                    self.S * g[s][i] - 4 * self.J[s][i], den, self.mode, self.Rp[s][i]
                )
                self.p[s][i] = self.p[s][i] + 2 * k
        if self.mode != "exact":
            g = self.curlT(self.C)
            for s in range(2):
                self.create(s, g[s])

    def create(self, s, g):
        over = np.abs(self.p[s]) > self.lim
        if not over.any():
            return
        w = np.broadcast_to(W, self.p[s].shape)[over]
        idx = np.broadcast_to(np.arange(7)[:, None, None, None], self.p[s].shape)[over]
        pn = self.p[s][over].astype(float)
        pc = np.clip(pn, -self.lim, self.lim)
        h = g[over].astype(float)
        n0 = self.nn[s][over]
        J0 = self.J[s][over] / self.S
        T = self.link(w, pn, h, J0, n0)
        m = (np.abs(pn - pc) // 2).astype(np.int64)
        if self.r > 0:
            rel = self.link(w, pn, h, J0, n0) - self.link(w, pc, h, J0, n0)
            m = np.minimum(
                m, np.floor(np.maximum(rel, 0) / (self.r * w)).astype(np.int64)
            )
        paid = self.r * w * m
        n1 = n0 + m
        pc = np.where(n1 == 0, pn, pc)
        a1 = self.a(n1, w)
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


def check(pw=False):
    n = (256, 1, 1)
    P = KP(n, 10**12, 10**7, 0.0, S=1, exact=True, pw=pw)
    x0 = 256
    launch(
        P,
        lambda x: 100.0
        * np.exp(-((x - x0) ** 2) / (2 * 16.0**2))
        * np.cos(2 * np.pi * (x - x0) / 32),
        np.array([0, 1.0, 0]),
        1.0,
    )
    P.nn = [np.full((7,) + n, 1000, dtype=np.int64) for _ in range(2)]
    P.Qd = 10**5
    h0 = P.H()
    for _ in range(2000):
        P.step()
    print(
        f"kpairs check (pw {pw}): float Kelvin pair + fixed plasma (n 1000, Qd 1e5) invariant H = |C|^2 + sum w p^2 - p.DtC/2 + 2Jp + "
        f"(2Qd/n)J^2: drift {P.H() / h0 - 1:.1e} after 2000 steps; current share {P.kinetic() / h0:.3f}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--n", type=int, default=1600)
    ap.add_argument("--Qd", type=int, default=10**7)
    ap.add_argument("--fs", default="1.2,0.8,0.4,0.2")
    ap.add_argument("--rf", default="0,0.5")
    ap.add_argument("--pols", default="y,yz")
    ap.add_argument("--amp", type=float, default=2.0e4)
    a = ap.parse_args()
    if a.check:
        check()
        check(True)
        return
    nx = 1024
    n = (nx, 1, 1)
    x0 = 700.0
    pols = {"y": np.array([0, 1.0, 0]), "yz": np.array([0, 1.0, 1.0]) / np.sqrt(2)}
    prof = (
        lambda x: a.amp
        * np.exp(-((x - x0) ** 2) / (2 * 64.0**2))
        * np.cos(2 * np.pi * (x - x0) / 32)
    )
    X = [2 * np.arange(nx) + s for s in range(2)]

    def dens(P):
        return [(W * P.p[s].astype(float) ** 2).sum(axis=(0, 2, 3)) for s in range(2)]

    def out(P):
        d = dens(P)
        r = sum(d[s][X[s] > x0 + 20].sum() for s in range(2))
        l = sum(d[s][X[s] < x0 - 20].sum() for s in range(2))
        return r, l

    free = {}
    for pn, pol in pols.items():
        P = KP(n, 10**12, a.Qd, 0.0)
        launch(P, prof, pol, 1.0)
        for _ in range(100):
            P.step()
        pk = [max(int(np.abs(P.p[s][i]).max()) for s in range(2)) for i in range(7)]
        P = KP(n, 10**12, a.Qd, 0.0)
        launch(P, prof, pol, 1.0)
        for _ in range(a.n):
            P.step()
        free[pn] = (out(P), pk)
    pky = max(free["y"][1])
    print(
        f"kpairs: Kelvin pair creation (rule as pairs2/3: per-link ceiling 2N on push, excess -> pairs with current, exact books, "
        f"rest r = rf x 4 x 2N x w per pair, S 100, Qd {a.Qd}); wave train lam 32 sig 64 along x, {a.n} steps (travel "
        f"{a.n * 0.354:.0f}); per-link free peaks pol y {free['y'][1]}, pol yz {free['yz'][1]}; ceiling = f x {pky} (pol y "
        f"max) for BOTH polarisations (same field amplitude)",
        flush=True,
    )
    for f in [float(v) for v in a.fs.split(",")]:
        N = max(1, int(f * pky / 2))
        for rf in [float(v) for v in a.rf.split(",")]:
            for pn, pol in pols.items():
                P = KP(n, N, a.Qd, rf * 4 * 2 * N)
                launch(P, prof, pol, 1.0)
                B0 = P.books()
                for _ in range(a.n):
                    P.step()
                r, l = out(P)
                fr, fl = free[pn][0]
                hexs, sq = int(P.per[:4].sum()), int(P.per[4:].sum())
                print(
                    f"  f {f:g} rf {rf:g} pol {pn}: light right {r / fr:.3f} left {l / fl:.3f}; books {P.books() / B0:.5f} "
                    f"(current {P.kinetic() / B0:.3f} rest {P.rest / B0:.3f} lost {P.lost / B0:.1e}); pairs {P.created:.2e} "
                    f"(hex {hexs:.2e} square {sq:.2e})",
                    flush=True,
                )


if __name__ == "__main__":
    main()
