import argparse

import numpy as np
from books import Q, helicity
from ehlat import curl, curlT
from helix import helix_A, launch
from remain import RField, observe


class DebtField(RField):
    def __init__(self, sh, N):
        super().__init__(sh, N, "carry")
        self.Dp = [np.zeros(sh) for _ in range(3)]
        self.Dc = [np.zeros(sh) for _ in range(3)]

    def step(self):
        g = curlT(self.C)
        p = self.push()
        for d in range(3):
            ke = -g[d] / 4.0
            lo = np.floor(ke)
            f = lambda dl: dl * (2 * p[d] - g[d] / 2) + dl**2
            fe = f(2 * ke)
            dlo = self.Dp[d] + fe - f(2 * lo)
            dhi = self.Dp[d] + fe - f(2 * (lo + 1))
            k = np.where(np.abs(dhi) < np.abs(dlo), lo + 1, lo)
            self.Dp[d] = np.where(k == lo, dlo, dhi)
            k = k.astype(np.int64)
            self.np_[d] = self.np_[d] + k
            self.nm[d] = self.nm[d] - k
        p = self.push()
        cp = curl(p)
        for d in range(3):
            ee = cp[d] / 2.0
            lo = np.floor(ee)
            h = lambda e: e * (2 * self.C[d] - cp[d] / 2) + e**2
            he = h(ee)
            dlo = self.Dc[d] + he - h(lo)
            dhi = self.Dc[d] + he - h(lo + 1)
            q = np.where(np.abs(dhi) < np.abs(dlo), lo + 1, lo)
            self.Dc[d] = np.where(q == lo, dlo, dhi)
            self.C[d] = self.C[d] + q.astype(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Ks", default="30,100,300,1000,10000")
    ap.add_argument("--n", type=int, default=3200)
    a = ap.parse_args()
    sh = (2048, 2, 2)
    lam, sig = 32.0, 48.0
    print(
        "debt: each cell rounds up or down so as to pay back its own energy debt (debt = what the exact increment would have "
        "done to the local invariant minus what the chosen integer increment did; kept per cell, a local field). Compared with "
        "carry and the unrounded rule: W drift, debt held, shape error, turns, energy outside the packet window (wake)",
        flush=True,
    )
    for K in [float(v) for v in a.Ks.split(",")]:
        A = helix_A(sh, lam, sig, 400, K * lam / (2 * np.pi), 1)
        Fx = RField(sh, 10**9, "away", exact=True)
        Fc = RField(sh, 10**9, "carry")
        Fd = DebtField(sh, 10**9)
        for F in (Fx, Fc, Fd):
            launch(F, A, -1.0)
        W0 = Q(Fd.push(), Fd.C)
        x = np.arange(sh[0])
        out = []
        for k in range(1, a.n + 1):
            for F in (Fx, Fc, Fd):
                F.step()
            if k in (200, 800, 3200):
                _, _, cx, yx, zx = observe(Fx, lam)
                win = np.abs(x - cx) < 4 * sig
                res = []
                for name, F in (("carry", Fc), ("debt", Fd)):
                    _, _, _, y, z = observe(F, lam)
                    err = np.sqrt(
                        (((y - yx) ** 2 + (z - zx) ** 2).sum()) / (yx**2 + zx**2).sum()
                    )
                    wake = (((y - yx) ** 2 + (z - zx) ** 2)[~win]).sum() / (
                        yx**2 + zx**2
                    ).sum()
                    hh, _ = helicity(F.push(), lam)
                    res.append(
                        f"{name} W {Q(F.push(), F.C) / W0 - 1:+.1e} err {err:.3f} wake {wake:.1e} turns {hh:+.3f}"
                    )
                held = (
                    sum(
                        float(np.abs(Fd.Dp[d]).sum() + np.abs(Fd.Dc[d]).sum())
                        for d in range(3)
                    )
                    / W0
                )
                out.append(f"step {k}: " + "; ".join(res) + f"; debt held {held:.1e}")
        print(f"  K {K:g}: " + " | ".join(out), flush=True)


if __name__ == "__main__":
    main()
