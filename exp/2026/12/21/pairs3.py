import argparse

import numpy as np
from pairs2 import P2, launch


class P3(P2):
    def __init__(self, sh, N, Qd, r, tau, nmax, mode, S=100):
        super().__init__(sh, N, Qd, r, tau, 0, S)
        self.nmax, self.mode = nmax, mode
        self.moved = 0

    def link(self, p, h, J, n):
        return self.hp(p, h, J) + self.a(n) * J**2

    def solve(self, p, h, n1, T, s):
        a1 = self.a(n1)
        D = p**2 - a1 * (p**2 - p * h / 2 - T)
        J = (p + s * np.sqrt(np.maximum(D, 0))) / np.where(a1 > 0, a1, 1)
        return np.rint(self.S * np.where(n1 > 0, J, 0.0)).astype(np.int64)

    def create(self, d, g):
        over = np.abs(self.p[d]) > self.lim
        if not over.any():
            return
        pn = self.p[d][over].astype(float)
        pc = np.clip(pn, -self.lim, self.lim)
        h = g[over].astype(float)
        n0 = self.n[d][over]
        J0 = self.J[d][over] / self.S
        T = self.link(pn, h, J0, n0)
        m = (np.abs(pn - pc) // 2).astype(np.int64)
        if self.mode == "heat":
            m = np.minimum(m, np.maximum(self.nmax - n0, 0))
        if self.r > 0:
            released = self.hp(pn, h, J0) - self.hp(pc, h, J0)
            m = np.minimum(
                m, np.floor(np.maximum(released, 0) / self.r).astype(np.int64)
            )
        paid = self.r * m
        n1 = n0 + m
        hold = n1 == 0
        pc = np.where(hold, pn, pc)
        s = np.sign(pn - pc + (pn - pc == 0) * np.sign(J0 + (J0 == 0)))
        Ji = self.solve(pc, h, n1, T - paid, s)
        self.p[d][over] = pc.astype(np.int64)
        self.n[d][over] = n1
        self.J[d][over] = Ji
        self.lost += float((T - paid - self.link(pc, h, Ji / self.S, n1)).sum())
        self.rest += float(paid.sum())
        self.created += int(m.sum())

    def spill(self, d, g):
        for shift in (1, -1):
            e = np.maximum(self.n[d] - self.nmax, 0) // 2
            if not e.any():
                return
            src = e > 0
            n0 = self.n[d][src]
            n1 = n0 - e[src]
            p = self.p[d][src].astype(float)
            h = g[src].astype(float)
            J0 = self.J[d][src] / self.S
            J1 = np.trunc(self.S * J0 * n1 / n0) / self.S
            Eo = np.zeros(self.n[d].shape)
            Eo[src] = self.link(p, h, J0, n0) - self.link(p, h, J1, n1)
            sg = np.zeros(self.n[d].shape)
            sg[src] = np.where(J0 != 0, np.sign(J0), 1.0)
            self.n[d][src] = n1
            self.J[d][src] = np.rint(self.S * J1).astype(np.int64)
            ein = np.roll(e, shift, axis=0)
            tgt = ein > 0
            Ein = np.roll(Eo, shift, axis=0)[tgt]
            st = np.roll(sg, shift, axis=0)[tgt]
            nt = self.n[d][tgt]
            pt = self.p[d][tgt].astype(float)
            ht = g[tgt].astype(float)
            T = self.link(pt, ht, self.J[d][tgt] / self.S, nt) + Ein
            nt1 = nt + ein[tgt]
            Jt = self.solve(pt, ht, nt1, T, st)
            self.n[d][tgt] = nt1
            self.J[d][tgt] = Jt
            self.lost += float((T - self.link(pt, ht, Jt / self.S, nt1)).sum())
            self.moved += int(e.sum())

    def step(self):
        P2.step(self)
        if self.mode == "spill":
            from ehlat import curlT

            g = curlT(self.C)
            for d in range(3):
                self.spill(d, g[d])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2400)
    ap.add_argument("--Qd", type=int, default=10**7)
    ap.add_argument("--f", type=float, default=0.4)
    ap.add_argument("--tau", type=int, default=0)
    ap.add_argument("--caps", default="0.5,0.1,0.01")
    ap.add_argument("--modes", default="heat,spill")
    ap.add_argument("--marks", default="600,1200")
    ap.add_argument("--rf", type=float, default=0.0)
    a = ap.parse_args()
    sh = (2048, 2, 2)
    x0, pk = 700, 19538.0
    marks = {int(v) for v in a.marks.split(",") if v}
    x = np.arange(sh[0])

    def go(F):
        launch(F, sh, 32.0, 64.0, x0, 2.0e5)
        B0 = F.books()
        rows = []
        for t in range(1, a.n + 1):
            F.step()
            if t in marks or t == a.n:
                B = F.books()
                nm = max(int(F.n[d].max()) for d in range(3))
                where = np.nonzero(sum(F.n[d] for d in range(3)).sum(axis=(1, 2)))[0]
                span = f"{where.min()}-{where.max()}" if len(where) else "-"
                rows.append(
                    f"{t}: books {B / B0:.5f} current {F.kinetic() / B0:.3f} rest {F.rest / B0:.3f} lost {F.lost / B0:.1e} pairs "
                    f"{sum(int(F.n[d].sum()) for d in range(3)):.2e} nmax {nm:.2e} at x {span}"
                )
                if not np.isfinite(B) or abs(B / B0) > 10:
                    rows[-1] += " BLOWUP"
                    break
        py = F.p[1].mean(axis=(1, 2)).astype(float)
        e = py**2
        return e[x > x0 + 20].sum(), e[x < x0 - 20].sum(), rows

    er0, el0, _ = go(P3(sh, 10**12, a.Qd, 0.0, 0, 10**18, "none"))
    N = int(a.f * pk / 2)
    print(
        f"pairs3: pair density ceiling nmax = cap x Qd per link (stability needs n <~ Qd/2). heat: no new pairs on a full link, "
        f"the excess field energy goes into the existing pairs' current; spill: links above the ceiling pass half their excess to each x neighbour every step, full or not "
        f"(excess diffuses outward through full regions; creation unlimited), carrying energy (source keeps its pair velocity, target current solved "
        f"so the books hold). f {a.f} tau {a.tau} rf {a.rf} Qd {a.Qd} S 100, {a.n} steps; light out vs free",
        flush=True,
    )
    for mode in a.modes.split(","):
        for cap in [float(v) for v in a.caps.split(",")]:
            F = P3(sh, N, a.Qd, a.rf * 4 * 2 * N, a.tau, int(cap * a.Qd), mode)
            er, el, rows = go(F)
            print(
                f"  {mode} cap {cap:g}: light right {er / er0:.3f} left {el / el0:.3f}; created {F.created:.2e} moved "
                f"{F.moved:.2e} | " + " | ".join(rows),
                flush=True,
            )


if __name__ == "__main__":
    main()
