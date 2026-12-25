import argparse

import numpy as np
from ehlat import curl, curlT
from remain import rnd


class Pair:
    def __init__(self, sh, N, r):
        self.N = N
        self.np_ = [np.full(sh, N, dtype=np.int64) for _ in range(3)]
        self.nm = [np.full(sh, N, dtype=np.int64) for _ in range(3)]
        self.C = [np.zeros(sh, dtype=np.int64) for _ in range(3)]
        self.Rp = [np.zeros(sh, dtype=np.int64) for _ in range(3)]
        self.Rc = [np.zeros(sh, dtype=np.int64) for _ in range(3)]
        self.r = r

    def push(self):
        return [self.np_[d] - self.nm[d] for d in range(3)]

    def move(self, d, k, keep):
        kc = np.clip(k, -self.np_[d], self.nm[d])
        if keep:
            self.Rp[d] = self.Rp[d] + 4 * self.r * (k - kc)
        self.np_[d] = self.np_[d] + kc
        self.nm[d] = self.nm[d] - kc
        return kc

    def half_p(self):
        g = curlT(self.C)
        for d in range(3):
            k, self.Rp[d] = rnd(-g[d], 4 * self.r, "carry", self.Rp[d])
            self.move(d, k, True)

    def half_c(self):
        cp = curl(self.push())
        for d in range(3):
            q, self.Rc[d] = rnd(cp[d], 2 * self.r, "carry", self.Rc[d])
            self.C[d] = self.C[d] + q


def energy_profile(P):
    p = P.push()
    return sum(
        p[d].astype(float) ** 2 + P.C[d].astype(float) ** 2 for d in range(3)
    ).sum(axis=(1, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Lx", type=int, default=3072)
    ap.add_argument("--kap", type=float, default=0.02)
    ap.add_argument("--NF", type=int, default=2000)
    ap.add_argument("--amp", type=float, default=20000.0)
    ap.add_argument("--lam", type=float, default=32.0)
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--rF", type=int, default=2)
    a = ap.parse_args()
    sh = (a.Lx, 2, 2)
    L = Pair(sh, 10**12, 1)
    F = Pair(sh, a.NF, a.rF)
    xs, xp = 200, 2400
    w = 2 * np.pi / a.lam * 0.5 * 0.99
    print(
        f"twofield: light (many-token pair, speed .5, unlimited) + finer field (same cells, speed {0.5 / a.rF:.3f}, ceiling "
        f"N {a.NF}, demand kept) coupled per link by push exchange (kappa {a.kap}; tokens conserved across both). A plane at x {xs} "
        f"drives light continuously (lam {a.lam}, push amplitude ~{a.amp:.0f}); probe at x {xp}. Light power at the probe vs time "
        f"(window average), finer-field energy along the path, and finer-field energy ahead of the light front",
        flush=True,
    )
    win = []
    x = np.arange(a.Lx)
    sig = np.zeros(a.Lx)
    sig[x < 120] = 0.05 * ((120 - x[x < 120]) / 120) ** 2
    r = x > a.Lx - 300
    sig[r] = 0.05 * ((x[r] - (a.Lx - 300)) / 300) ** 2
    sig3 = sig[:, None, None]
    for t in range(1, a.n + 1):
        kz = int(round(a.amp * np.sin(w * t) * min(1.0, t / 100) / 2))
        L.np_[1][xs] += kz
        L.nm[1][xs] -= kz
        L.half_p()
        F.half_p()
        if a.kap > 0:
            pl, pf = L.push(), F.push()
            for d in range(3):
                m, _ = rnd(
                    np.rint(a.kap * (pl[d] - pf[d])).astype(np.int64), 4, "away", None
                )
                mc = F.move(d, m, False)
                L.np_[d] = L.np_[d] - mc
                L.nm[d] = L.nm[d] + mc
        L.half_c()
        F.half_c()
        for P in (L, F):
            pp = P.push()
            for d in range(3):
                k = np.rint(-sig3 * pp[d] / 2).astype(np.int64)
                P.np_[d] = P.np_[d] + k
                P.nm[d] = P.nm[d] - k
                P.C[d] = P.C[d] - np.rint(sig3 * P.C[d]).astype(np.int64)
        py = L.push()[1][xp].mean()
        win.append(float(py) ** 2)
        if t % 600 == 0:
            eF = energy_profile(F)
            eL = energy_profile(L)
            front = xs + 0.5 * t
            ahead = eF[(x > front + 50) & (x < a.Lx - 300)].sum()
            path = eF[(x > xs) & (x < min(front, a.Lx - 300))].sum()
            pw = np.mean(win[-200:]) / (a.amp / 2) ** 2 if len(win) >= 200 else 0
            fmax = max(int(np.abs(F.push()[d]).max()) for d in range(3))
            print(
                f"  t {t}: light front at {min(front, a.Lx):.0f}; probe power {pw:.4f}; finer field: on the path {path:.3e}, ahead of "
                f"the front {ahead:.3e}, peak push / ceiling {fmax / (2 * a.NF):.2f}; light energy total {eL.sum():.3e}",
                flush=True,
            )


if __name__ == "__main__":
    main()
