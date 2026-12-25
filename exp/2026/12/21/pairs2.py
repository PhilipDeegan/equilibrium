import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "20"))
from books import Q as Wfield
from ehlat import curl, curlT
from pairs import launch
from remain import rnd


def even(x):
    return 2 * np.rint(x / 2).astype(np.int64)


class P2:
    def __init__(self, sh, N, Qd, r, tau, nfloor=0, S=1):
        z = lambda: [np.zeros(sh, dtype=np.int64) for _ in range(3)]
        self.p, self.C, self.n, self.J = z(), z(), z(), z()
        self.Rp, self.Rc, self.RJ, self.RpJ = z(), z(), z(), z()
        self.S = S
        self.Rr = [np.zeros(sh) for _ in range(3)]
        self.lim, self.Qd, self.r, self.tau = 2 * N, Qd, r, tau
        self.nfloor = nfloor
        self.rest = 0.0
        self.lost = 0.0
        self.created = 0
        self.annihilated = 0

    def a(self, n):
        return np.where(n > 0, 2.0 * self.Qd / np.maximum(n, 1), 0.0)

    def H(self):
        e = Wfield(self.p, self.C)
        for d in range(3):
            J = self.J[d] / self.S
            e += float((self.a(self.n[d]) * J**2 - 2 * self.p[d] * J).sum())
        return e

    def books(self):
        return self.H() + self.rest + self.lost

    def kinetic(self):
        return sum(
            float((self.a(self.n[d]) * (self.J[d] / self.S) ** 2).sum())
            for d in range(3)
        )

    def step(self):
        g = curlT(self.C)
        for d in range(3):
            k, self.Rp[d] = rnd(-g[d], 4, "carry", self.Rp[d])
            t, self.RpJ[d] = rnd(self.J[d], self.S, "carry", self.RpJ[d])
            self.p[d] = self.p[d] + 2 * k - 2 * t
            dj, self.RJ[d] = rnd(
                self.S * self.n[d] * self.p[d], self.Qd, "carry", self.RJ[d]
            )
            self.J[d] = self.J[d] + dj
        cp = curl(self.p)
        for d in range(3):
            q, self.Rc[d] = rnd(cp[d], 2, "carry", self.Rc[d])
            self.C[d] = self.C[d] + q
        g = curlT(self.C)
        for d in range(3):
            self.create(d, g[d])
            if self.tau:
                self.recombine(d, g[d])

    def hp(self, p, h, J):
        return p**2 - p * h / 2 - 2 * p * J

    def create(self, d, g):
        over = np.abs(self.p[d]) > self.lim
        if not over.any():
            return
        pn = self.p[d][over].astype(float)
        pc = np.clip(pn, -self.lim, self.lim)
        h = g[over].astype(float)
        n0 = self.n[d][over]
        J0 = self.J[d][over] / self.S
        T = self.hp(pn, h, J0) + self.a(n0) * J0**2
        released = self.hp(pn, h, J0) - self.hp(pc, h, J0)
        m = (np.abs(pn - pc) // 2).astype(np.int64)
        if self.r > 0:
            m = np.minimum(
                m, np.floor(np.maximum(released, 0) / self.r).astype(np.int64)
            )
        paid = self.r * m
        n1 = n0 + m
        a1 = self.a(n1)
        c0 = pc**2 - pc * h / 2 - (T - paid)
        D = pc**2 - a1 * c0
        s = np.sign(pn - pc)
        ok = (D >= 0) & (n1 > 0)
        J1 = np.where(
            ok, (pc + s * np.sqrt(np.maximum(D, 0))) / np.where(a1 > 0, a1, 1), 0.0
        )
        Ji = np.rint(self.S * J1).astype(np.int64)
        self.p[d][over] = pc.astype(np.int64)
        self.n[d][over] = n1
        self.J[d][over] = Ji
        Jf = Ji / self.S
        after = self.hp(pc, h, Jf) + a1 * Jf**2
        self.lost += float((T - paid - after).sum())
        self.rest += float(paid.sum())
        self.created += int(m.sum())

    def recombine(self, d, g):
        sel = (self.n[d] > 0) & (np.abs(self.p[d]) < self.lim)
        if not sel.any():
            return
        n0 = self.n[d][sel]
        m = np.where(n0 <= self.nfloor, n0, (n0 + self.tau - 1) // self.tau)
        n1 = n0 - m
        p = self.p[d][sel].astype(float)
        h = g[sel].astype(float)
        J0 = self.J[d][sel] / self.S
        J1 = np.trunc(self.S * J0 * n1 / n0) / self.S
        E0 = self.hp(p, h, J0) + self.a(n0) * J0**2
        E1 = self.hp(p, h, J1) + self.a(n1) * J1**2
        E = E0 - E1 + self.r * m
        b = 2 * p - h / 2 - 2 * J1
        s = np.where(J0 != 0, np.sign(J0), np.where(p != 0, np.sign(p), 1.0))
        disc = np.maximum(b**2 + 4 * E, 0)
        dx = (-b + s * np.sqrt(disc)) / 2 + self.Rr[d][sel]
        dp = even(dx)
        self.Rr[d][sel] = dx - dp
        pn = p + dp
        self.p[d][sel] = pn.astype(np.int64)
        self.n[d][sel] = n1
        self.J[d][sel] = np.rint(self.S * J1).astype(np.int64)
        E2 = self.hp(pn, h, J1) + self.a(n1) * J1**2
        self.lost += float((E0 + self.r * m - E2).sum())
        self.rest -= float((self.r * m).sum())
        self.annihilated += int(m.sum())


def run(sh, x0, a, N, r, tau, n, ref=None, marks=()):
    F = P2(sh, N, a.Qd, r, tau, a.nfloor, a.S)
    launch(F, sh, a.lam, a.sig, x0, a.amp)
    B0 = F.books()
    x = np.arange(sh[0])
    rows = []
    for t in range(1, n + 1):
        F.step()
        if t in marks or t == n:
            B = F.books()
            if not np.isfinite(B):
                rows.append(f"{t}: NONFINITE")
                break
            rows.append(
                f"{t}: books {B / B0:.5f} (field+cross {(F.H() - F.kinetic()) / B0:.3f} current {F.kinetic() / B0:.3f} "
                f"rest {F.rest / B0:.3f} lost {F.lost / B0:.1e}) pairs {sum(int(F.n[d].sum()) for d in range(3)):.2e}"
            )
    py = F.p[1].mean(axis=(1, 2)).astype(float)
    e = py**2
    er, el = e[x > x0 + 20].sum(), e[x < x0 - 20].sum()
    return F, (er, el), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, default=32.0)
    ap.add_argument("--sig", type=float, default=64.0)
    ap.add_argument("--amp", type=float, default=2.0e5)
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--Qd", type=int, default=10**7)
    ap.add_argument("--fs", default="1.2,0.8,0.4")
    ap.add_argument("--rf", default="0")
    ap.add_argument("--taus", default="0")
    ap.add_argument("--marks", default="")
    ap.add_argument("--nfloor", type=int, default=0)
    ap.add_argument("--S", type=int, default=1)
    a = ap.parse_args()
    sh = (2048, 2, 2)
    x0 = 700
    pk = 19538.0
    marks = tuple(int(v) for v in a.marks.split(",") if v)
    _, ref, rows = run(sh, x0, a, 10**12, 0.0, 0, a.n)
    print(
        f"pairs2: exact books H = W(p,C) + sum (2Qd/n) J^2 - 2 p J (invariant of the coupled step at fixed n); creation at the "
        f"step boundary: push clipped to 2N, pairs = excess/2 (fewer if rest cost r = rf*4*2N per pair is unaffordable), J solved "
        f"so H(after) + rest = H(before); recombination (tau>0): links no longer above the ceiling lose ceil(n/tau) pairs per "
        f"step, their current share + rest returned to push along the current. Qd {a.Qd}, current in units 1/S, S {a.S}, nfloor {a.nfloor} (all remaining pairs annihilate at or below it), {a.n} steps. free: {rows[-1]}",
        flush=True,
    )
    for f in [float(v) for v in a.fs.split(",")]:
        N = max(1, int(f * pk / 2))
        for rf in [float(v) for v in a.rf.split(",")]:
            for tau in [int(v) for v in a.taus.split(",")]:
                F, (er, el), rows = run(
                    sh, x0, a, N, rf * 4 * 2 * N, tau, a.n, marks=marks
                )
                print(
                    f"  f {f:g} rf {rf:g} tau {tau}: light right {er / ref[0]:.3f} left {el / ref[1]:.3f}; created "
                    f"{F.created:.2e} annihilated {F.annihilated:.2e} | "
                    + " | ".join(rows),
                    flush=True,
                )


if __name__ == "__main__":
    main()
