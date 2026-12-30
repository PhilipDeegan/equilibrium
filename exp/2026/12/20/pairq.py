import argparse

import numpy as np
from ehlat import curl, curlT


def rdiv(x, s):
    return np.sign(x) * ((np.abs(x) + s // 2) // s)


class PairQ:
    def __init__(self, N, sh, s, exact=False):
        self.np_ = [np.full(sh, N, dtype=np.int64) for _ in range(3)]
        self.nm = [np.full(sh, N, dtype=np.int64) for _ in range(3)]
        self.C = [np.zeros(sh, dtype=np.int64) for _ in range(3)]
        self.s = s
        self.exact = exact
        if exact:
            self.np_ = [x.astype(float) for x in self.np_]
            self.nm = [x.astype(float) for x in self.nm]
            self.C = [x.astype(float) for x in self.C]
        self.clamped = 0

    def push(self):
        return [self.np_[d] - self.nm[d] for d in range(3)]

    def step(self):
        g = curlT(self.C)
        for d in range(3):
            if self.exact:
                k = -g[d] / (2 * self.s)
            else:
                k = rdiv(-g[d], 2 * self.s)
                lim_hi = self.nm[d]
                lim_lo = -self.np_[d]
                kc = np.clip(k, lim_lo, lim_hi)
                self.clamped += int((kc != k).sum())
                k = kc
            self.np_[d] = self.np_[d] + k
            self.nm[d] = self.nm[d] - k
        p = self.push()
        cp = curl(p)
        self.C = [
            self.C[d] + (cp[d] / self.s if self.exact else rdiv(cp[d], self.s))
            for d in range(3)
        ]

    def energy(self):
        p = self.push()
        return 0.5 * sum(
            float(
                (p[d].astype(float) ** 2).sum() + (self.C[d].astype(float) ** 2).sum()
            )
            for d in range(3)
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Lx", type=int, default=512)
    ap.add_argument("--Lt", type=int, default=8)
    ap.add_argument("--N", type=int, default=100000)
    ap.add_argument("--K", type=int, default=1000)
    ap.add_argument("--w", type=float, default=8.0)
    ap.add_argument("--s", type=int, default=2)
    ap.add_argument("--n", type=int, default=600)
    a = ap.parse_args()
    sh = (a.Lx, a.Lt, a.Lt)
    x = np.arange(a.Lx)
    x0 = a.Lx / 2
    prof = np.exp(-((x - x0) ** 2) / (2 * a.w**2))
    runs = {}
    for exact in (False, True):
        P = PairQ(a.N, sh, a.s, exact)
        add = a.K * prof[:, None, None] * np.ones(sh)
        P.C[2] = P.C[2] + (add if exact else np.rint(add).astype(np.int64))
        runs[exact] = P
    e0 = runs[False].energy()
    tot0 = sum(
        int(runs[False].np_[d].sum() + runs[False].nm[d].sum()) for d in range(3)
    )
    print(
        f"pairq: each link holds many tokens (background {a.N} per link, push 0); exchange only (no hop): circulation demands a "
        f"push change, the site moves whole tokens between opposite links (push changes by 2 per token, count kept), then face "
        f"circulation changes by the circulation of the new push; both by 1/{a.s} (half-steps); launch circulation band peak "
        f"{a.K} counts, width {a.w}; integer rule vs the same rule without rounding",
        flush=True,
    )
    for k in range(1, a.n + 1):
        for P in runs.values():
            P.step()
        if k in (25, 50, 100, 200, 400, 600):
            I, F = runs[False], runs[True]
            ci = I.C[2].sum(axis=(1, 2)) / (a.Lt**2)
            cf = F.C[2].sum(axis=(1, 2)) / (a.Lt**2)
            pk = np.argsort(np.abs(ci))[::-1]
            right = int(np.argmax(np.where(x > x0, np.abs(ci), 0)))
            left = int(np.argmax(np.where(x < x0, np.abs(ci), 0)))
            centre = np.abs(ci[int(x0) - 3 : int(x0) + 4]).max()
            dev = np.sqrt(((ci - cf) ** 2).sum() / (cf**2).sum())
            tot = sum(int(I.np_[d].sum() + I.nm[d].sum()) for d in range(3))
            print(
                f"  step {k}: pulses at {left} and {right} (speed {(right - x0) / k:.3f}/step), peaks {ci[left]:.0f} / {ci[right]:.0f} "
                f"(launch {a.K}), left at the launch site {centre:.0f}; energy {I.energy() / e0:.4f} (no-rounding "
                f"{F.energy() / e0:.4f}); integer vs no-rounding profile difference {dev:.2e}; tokens {tot - tot0:+d}; "
                f"clamped {I.clamped}",
                flush=True,
            )


if __name__ == "__main__":
    main()
