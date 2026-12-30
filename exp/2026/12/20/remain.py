import argparse

import numpy as np
from ehlat import curl, curlT
from helix import helix_A, launch
from pairq3 import Field


def rnd(x, s, mode, R=None):
    if mode == "away":
        return np.sign(x) * ((np.abs(x) + s // 2) // s), None
    if mode == "even":
        q, r = np.divmod(x, s)
        up = (2 * r > s) | ((2 * r == s) & (q % 2 == 1))
        return q + up, None
    if mode == "floor":
        return x // s, None
    if mode == "carry":
        t = x + R
        q = np.floor_divide(t + s // 2, s)
        return q, t - q * s
    raise ValueError(mode)


class RField(Field):
    def __init__(self, sh, N, mode, exact=False):
        super().__init__(sh, N)
        self.mode = mode
        self.exact = exact
        if exact:
            self.np_ = [x.astype(float) for x in self.np_]
            self.nm = [x.astype(float) for x in self.nm]
            self.C = [x.astype(float) for x in self.C]
        self.Rp = [np.zeros(sh, dtype=np.int64) for _ in range(3)]
        self.Rc = [np.zeros(sh, dtype=np.int64) for _ in range(3)]

    def step(self):
        g = curlT(self.C)
        for d in range(3):
            if self.exact:
                dp = -g[d] / 2
                self.np_[d] = self.np_[d] + dp / 2
                self.nm[d] = self.nm[d] - dp / 2
            else:
                k, self.Rp[d] = rnd(-g[d], 4, self.mode, self.Rp[d])
                self.np_[d] = self.np_[d] + k
                self.nm[d] = self.nm[d] - k
        p = self.push()
        cp = curl(p)
        for d in range(3):
            if self.exact:
                self.C[d] = self.C[d] + cp[d] / 2
            else:
                q, self.Rc[d] = rnd(cp[d], 2, self.mode, self.Rc[d])
                self.C[d] = self.C[d] + q


def observe(F, lam):
    p = F.push()
    py = p[1].mean(axis=(1, 2)).astype(float)
    pz = p[2].mean(axis=(1, 2)).astype(float)
    e = py**2 + pz**2
    h = py * np.gradient(pz) - pz * np.gradient(py)
    x = np.arange(len(py))
    return (
        e.sum(),
        (h.sum() / e.sum()) * lam / (2 * np.pi),
        (x * e).sum() / e.sum(),
        py,
        pz,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Lx", type=int, default=2048)
    ap.add_argument("--Lt", type=int, default=4)
    ap.add_argument("--lam", type=float, default=32.0)
    ap.add_argument("--sig", type=float, default=48.0)
    ap.add_argument("--Ks", default="3,10,30,100,1000")
    ap.add_argument("--modes", default="away,even,floor,carry")
    ap.add_argument("--n", type=int, default=1600)
    a = ap.parse_args()
    sh = (a.Lx, a.Lt, a.Lt)
    print(
        f"remain: circular packet (lam {a.lam}, sigma {a.sig}) in the many-token pair, {a.n} steps (~{a.n // 2} sites); "
        f"remainder handling: away = round half away from zero (used so far), even = round half to even (unbiased ties, "
        f"stateless), floor = always down (fully biased), carry = each site keeps its remainder (residue, a few states) and adds "
        f"it next step; compared with the same rule unrounded: energy ratio, turn density (1 = launch), position lag (sites), "
        f"shape error (rms vs unrounded)",
        flush=True,
    )
    for K in [float(v) for v in a.Ks.split(",")]:
        amp = K * a.lam / (2 * np.pi)
        A = helix_A(sh, a.lam, a.sig, 300, amp, 1)
        Fx = RField(sh, 10**9, "away", exact=True)
        launch(Fx, A, -1.0)
        runs = {m: RField(sh, 10**9, m) for m in a.modes.split(",")}
        for F in runs.values():
            launch(F, A, -1.0)
        e0 = observe(Fx, a.lam)[0]
        for _ in range(a.n):
            Fx.step()
            for F in runs.values():
                F.step()
        ex, dx, cx, yx, zx = observe(Fx, a.lam)
        out = [f"unrounded E {ex / e0:.4f} dens {dx:+.3f}"]
        for m, F in runs.items():
            e, d, c, y, z = observe(F, a.lam)
            err = np.sqrt(
                (((y - yx) ** 2 + (z - zx) ** 2).sum()) / (yx**2 + zx**2).sum()
            )
            out.append(
                f"{m}: E {e / e0:.3f} dens {d:+.3f} lag {cx - c:+.2f} err {err:.3f}"
            )
        print(f"  K {K:g}: " + " | ".join(out), flush=True)


if __name__ == "__main__":
    main()
