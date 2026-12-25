import argparse

import numpy as np
from books import Q
from ehlat import curl, curlT
from remain import rnd


class CField:
    def __init__(self, sh, N, keep=False):
        self.keep = keep
        self.np_ = [np.full(sh, N, dtype=np.int64) for _ in range(3)]
        self.nm = [np.full(sh, N, dtype=np.int64) for _ in range(3)]
        self.C = [np.zeros(sh, dtype=np.int64) for _ in range(3)]
        self.Rp = [np.zeros(sh, dtype=np.int64) for _ in range(3)]
        self.Rc = [np.zeros(sh, dtype=np.int64) for _ in range(3)]
        self.unmet = 0

    def push(self):
        return [self.np_[d] - self.nm[d] for d in range(3)]

    def step(self):
        g = curlT(self.C)
        for d in range(3):
            k, self.Rp[d] = rnd(-g[d], 4, "carry", self.Rp[d])
            kc = np.clip(k, -self.np_[d], self.nm[d])
            self.unmet += int(np.abs(k - kc).sum())
            if self.keep:
                self.Rp[d] = self.Rp[d] + 4 * (k - kc)
            self.np_[d] = self.np_[d] + kc
            self.nm[d] = self.nm[d] - kc
        cp = curl(self.push())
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


def measure(F, sh, x0, k, lam):
    py = F.push()[1].mean(axis=(1, 2)).astype(float)
    x = np.arange(sh[0])
    right = x > x0 + 20
    e = py**2
    cen = (x[right] * e[right]).sum() / max(e[right].sum(), 1e-30)
    sp = np.abs(np.fft.rfft(np.where(right, py, 0))) ** 2
    kk = np.fft.rfftfreq(sh[0])
    k1 = 1 / lam
    band = lambda f: sp[(kk > f * 0.8) & (kk < f * 1.2)].sum()
    h3 = band(3 * k1) / max(band(k1), 1e-30)
    left = x < x0 - 20
    return py, cen, h3, e[right].sum(), e[left].sum(), np.abs(py[right]).max()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, default=32.0)
    ap.add_argument("--sig", type=float, default=64.0)
    ap.add_argument("--amp", type=float, default=2.0e5)
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--fs", default="100,2,1.2,1,0.8,0.6,0.4,0.2")
    ap.add_argument("--keep", type=int, default=0)
    a = ap.parse_args()
    sh = (2048, 2, 2)
    x0 = 700
    F = CField(sh, 10**12)
    launch(F, sh, a.lam, a.sig, x0, a.amp)
    for _ in range(200):
        F.step()
    pk = float(np.abs(F.push()[1]).max())
    print(
        f"clamp: many-token pair with a finite background N tokens per link: a cell cannot move more tokens than it holds, so "
        f"|push| <= 2N (the ceiling); unmet demand {'kept in the cell remainder (re-applied when room)' if a.keep else 'dropped'}. Wave train lam {a.lam}, envelope {a.sig}, launched as circulation "
        f"(splits both ways); free push peak {pk:.0f}. f = 2N / free peak. Measured on the right-going half after {a.n} steps: "
        f"energy share (vs free), speed, 3rd-harmonic power ratio, peak push / ceiling, unmet demand; and invariant W",
        flush=True,
    )
    ref = None
    for f in [float(v) for v in a.fs.split(",")]:
        N = max(1, int(f * pk / 2))
        F = CField(sh, N, a.keep == 1)
        launch(F, sh, a.lam, a.sig, x0, a.amp)
        W0 = Q(F.push(), F.C)
        for _ in range(a.n):
            F.step()
        py, cen, h3, er, el, mx = measure(F, sh, x0, a.n, a.lam)
        if ref is None:
            ref = (er, cen)
        print(
            f"  f {f:g} (N {N}): right energy {er / ref[0]:.3f}, left {el / ref[0]:.3f}, speed {(cen - x0) / a.n:.4f} "
            f"(free {(ref[1] - x0) / a.n:.4f}), 3rd harmonic {h3:.2e}, peak/ceiling {mx / (2 * N):.3f}, unmet "
            f"{F.unmet:.2e}, W {Q(F.push(), F.C) / W0:.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
