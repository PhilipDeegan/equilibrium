import argparse

import numpy as np
from books import Q as Wfield
from ehlat import curl, curlT
from remain import rnd


class PField:
    def __init__(self, sh, N, Qd, cost):
        self.p = [np.zeros(sh, dtype=np.int64) for _ in range(3)]
        self.C = [np.zeros(sh, dtype=np.int64) for _ in range(3)]
        self.n = [np.zeros(sh, dtype=np.int64) for _ in range(3)]
        self.J = [np.zeros(sh, dtype=np.int64) for _ in range(3)]
        self.Rp = [np.zeros(sh, dtype=np.int64) for _ in range(3)]
        self.Rc = [np.zeros(sh, dtype=np.int64) for _ in range(3)]
        self.RJ = [np.zeros(sh, dtype=np.int64) for _ in range(3)]
        self.lim = 2 * N
        self.Qd = Qd
        self.cost = cost
        self.rest = 0.0
        self.created = 0

    def kinetic(self):
        e = 0.0
        for d in range(3):
            m = self.n[d] > 0
            e += float(
                (2 * self.Qd * self.J[d][m].astype(float) ** 2 / self.n[d][m]).sum()
            )
        return e

    def step(self):
        g = curlT(self.C)
        for d in range(3):
            k, self.Rp[d] = rnd(-g[d], 4, "carry", self.Rp[d])
            pn = self.p[d] + 2 * k
            over = np.abs(pn) > self.lim
            if over.any():
                pc = np.clip(pn, -self.lim, self.lim)
                exc = pn - pc
                dE = pn[over].astype(float) ** 2 - pc[over].astype(float) ** 2
                new = np.abs(exc[over]) // 2
                n_old = self.n[d][over]
                n_new = n_old + new
                J_old = self.J[d][over].astype(float)
                Kold = np.where(
                    n_old > 0, 2 * self.Qd * J_old**2 / np.maximum(n_old, 1), 0.0
                )
                rest = np.minimum(self.cost * new, dE)
                Knew = Kold + dE - rest
                sgn = np.sign(exc[over])
                Jn = sgn * np.sqrt(Knew * n_new / (2 * self.Qd))
                self.J[d][over] = np.rint(Jn).astype(np.int64)
                self.n[d][over] = n_new
                self.rest += float(rest.sum())
                self.created += int(new.sum())
                pn = pc
            self.p[d] = pn
        for d in range(3):
            self.p[d] = self.p[d] - 2 * self.J[d]
            dj, self.RJ[d] = rnd(self.n[d] * self.p[d], self.Qd, "carry", self.RJ[d])
            self.J[d] = self.J[d] + dj
        cp = curl(self.p)
        for d in range(3):
            q, self.Rc[d] = rnd(cp[d], 2, "carry", self.Rc[d])
            self.C[d] = self.C[d] + q


def launch(F, sh, lam, sig, x0, amp):
    x = np.arange(sh[0], dtype=float)
    Ay = (
        amp
        * np.exp(-((x - x0) ** 2) / (2 * sig**2))
        * np.cos(2 * np.pi * (x - x0) / lam)
    )
    A = [
        np.zeros(sh, dtype=np.int64),
        np.broadcast_to(np.rint(Ay)[:, None, None], sh).astype(np.int64).copy(),
        np.zeros(sh, dtype=np.int64),
    ]
    c = curl(A)
    F.C = [F.C[d] + c[d] for d in range(3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, default=32.0)
    ap.add_argument("--sig", type=float, default=64.0)
    ap.add_argument("--amp", type=float, default=2.0e5)
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--Qd", type=int, default=10**7)
    ap.add_argument("--cost", type=float, default=0.0)
    ap.add_argument("--fs", default="100,1.2,0.8,0.4,0.2")
    a = ap.parse_args()
    sh = (2048, 2, 2)
    x0 = 700
    F = PField(sh, 10**12, a.Qd, a.cost)
    launch(F, sh, a.lam, a.sig, x0, a.amp)
    for _ in range(200):
        F.step()
    pk = float(np.abs(F.p[1]).max())
    print(
        f"pairs: ceiling |push| <= 2N; push beyond it is not dropped or stored but CREATES pairs on that link (count = excess "
        f"tokens), which carry a current: push -= 2J, J += n*push/Qd (cold-plasma drift, Qd {a.Qd}); the field energy above the "
        f"ceiling goes into the pairs' current energy 2 Qd J^2/n (minus a rest cost {a.cost} per pair). Wave train as in clamp.py, "
        f"free peak {pk:.0f}; after {a.n} steps: light energy right / left (vs free), books = (field W + current + rest) / "
        f"initial W, pairs created, where the energy sits",
        flush=True,
    )
    ref = None
    x = np.arange(sh[0])
    for f in [float(v) for v in a.fs.split(",")]:
        N = max(1, int(f * pk / 2))
        F = PField(sh, N, a.Qd, a.cost)
        launch(F, sh, a.lam, a.sig, x0, a.amp)
        W0 = Wfield(F.p, F.C)
        for _ in range(a.n):
            F.step()
        py = F.p[1].mean(axis=(1, 2)).astype(float)
        e = py**2
        er, el = e[x > x0 + 20].sum(), e[x < x0 - 20].sum()
        if ref is None:
            ref = (er, el)
        Wf = Wfield(F.p, F.C)
        K = F.kinetic()
        npairs = sum(int(F.n[d].sum()) for d in range(3))
        where = np.nonzero(sum(F.n[d] for d in range(3)).sum(axis=(1, 2)))[0]
        span = f"{where.min()}-{where.max()}" if len(where) else "-"
        print(
            f"  f {f:g} (N {N}): light right {er / ref[0]:.3f} left {el / ref[1]:.3f}; books {(Wf + K + F.rest) / W0:.4f} "
            f"(field {Wf / W0:.3f}, current {K / W0:.3f}, rest {F.rest / W0:.3f}); pairs {npairs:.2e} at x {span}",
            flush=True,
        )


if __name__ == "__main__":
    main()
