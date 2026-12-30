import argparse
import time

import numpy as np
from ehlat import curl, curlT
from pairq import rdiv


class Field:
    def __init__(self, sh, N, s=2):
        self.np_ = [np.full(sh, N, dtype=np.int64) for _ in range(3)]
        self.nm = [np.full(sh, N, dtype=np.int64) for _ in range(3)]
        self.C = [np.zeros(sh, dtype=np.int64) for _ in range(3)]
        self.s = s
        self.car = None

    def carriers(self, mask, sigma, cap):
        self.car = mask
        self.sigma = sigma
        self.cap = cap
        self.store = [np.zeros(int(mask.sum()), dtype=np.int64) for _ in range(3)]
        self.taken = 0
        self.released = 0

    def push(self):
        return [self.np_[d] - self.nm[d] for d in range(3)]

    def move(self, d, k):
        k = np.clip(k, -self.np_[d], self.nm[d])
        self.np_[d] = self.np_[d] + k
        self.nm[d] = self.nm[d] - k

    def step(self):
        g = curlT(self.C)
        for d in range(3):
            self.move(d, rdiv(-g[d], 2 * self.s))
        if self.car is not None:
            p = self.push()
            for d in range(3):
                pc = p[d][self.car]
                want = rdiv(-pc * self.sigma, 2).astype(np.int64)
                if self.cap is not None:
                    st = self.store[d]
                    want = np.clip(want, -((self.cap - st) // 2), (st + self.cap) // 2)
                k = np.zeros_like(p[d])
                k[self.car] = want
                before = self.push()[d][self.car]
                self.move(d, k)
                after = self.push()[d][self.car]
                self.store[d] = self.store[d] - (after - before)
        p = self.push()
        cp = curl(p)
        self.C = [self.C[d] + rdiv(cp[d], self.s) for d in range(3)]

    def energy(self):
        p = self.push()
        return 0.5 * sum(
            float(
                (p[d].astype(float) ** 2).sum() + (self.C[d].astype(float) ** 2).sum()
            )
            for d in range(3)
        )

    def edens(self):
        p = self.push()
        return 0.5 * sum(
            p[d].astype(float) ** 2 + self.C[d].astype(float) ** 2 for d in range(3)
        )


def band(sh, axis, K, w, c0, polar=2):
    L = sh[axis]
    x = np.arange(L)
    prof = K * np.exp(-((x - c0) ** 2) / (2 * w**2))
    shape = [1, 1, 1]
    shape[axis] = L
    A0 = [np.zeros(sh) for _ in range(3)]
    A0[polar] = np.broadcast_to(prof.reshape(shape), sh).copy()
    return A0


def diag_band(sh, dirv, K, w):
    m = sh[0]
    X = np.meshgrid(*[np.arange(n) for n in sh], indexing="ij")
    u = sum(X[i] * dirv[i] for i in range(3)) % m
    prof = K * np.exp(-((u - m / 2) ** 2) / (2 * w**2))
    pol = np.cross(dirv, (0, 0, 1)) if tuple(dirv) != (0, 0, 1) else np.array([1, 0, 0])
    if np.abs(pol).sum() == 0:
        pol = np.array([0, 1, -1]) if dirv[0] else np.array([1, 0, 0])
    pol = pol / np.abs(pol).max()
    return [prof * pol[d] for d in range(3)], u


def launch(F, A0):
    Ai = [np.rint(x).astype(np.int64) for x in A0]
    c = curl(Ai)
    F.C = [F.C[d] + c[d] for d in range(3)]


def iso(a):
    m = a.m
    sh = (m, m, m)
    print(
        f"iso: band of circulation along a direction (uniform across it, periodic box {m}, width {a.w} sites along the direction), "
        f"splits into two halves; speed = growth of the energy-weighted mean distance from the launch plane",
        flush=True,
    )
    for name, dv in (("x", (1, 0, 0)), ("xy", (1, 1, 0)), ("xyz", (1, 1, 1))):
        dv = np.array(dv)
        norm = np.linalg.norm(dv)
        F = Field(sh, a.N)
        A0, u = diag_band(sh, dv, a.K, a.w * norm)
        launch(F, A0)
        e0 = F.energy()
        dist = (((u - m / 2 + m / 2) % m) - m / 2) / norm
        res = []
        for k in range(1, a.n + 1):
            F.step()
            if k % 10 == 0:
                e = F.edens()
                res.append((k, float((e * np.abs(dist)).sum() / e.sum())))
        sp = [(res[i + 1][1] - res[i][1]) / 10 for i in range(1, len(res) - 1)]
        print(
            f"  direction {name}: mean distance "
            + " ".join(f"{r[0]}:{r[1]:.2f}" for r in res)
            + f"; speed {np.mean(sp):.4f} +- {np.std(sp):.4f}/step; energy {F.energy() / e0:.4f}",
            flush=True,
        )


def cross(a):
    m = a.m
    sh = (m, m, m)
    print(
        f"cross: two circulation bands, one across x, one across y (both polarised along z), crossing; scattered = run(A+B) - "
        f"run(A) - run(B), share of energy; box {m}, {a.n} steps",
        flush=True,
    )
    for K in [int(x) for x in a.Ks.split(",")]:
        A = band(sh, 0, K, a.w, m / 4)
        B = band(sh, 1, K, a.w, m / 4, polar=2)
        out = {}
        for name, parts in (("a", [A]), ("b", [B]), ("ab", [A, B])):
            F = Field(sh, a.N)
            for P in parts:
                launch(F, P)
            if name == "ab":
                e0 = F.energy()
            for _ in range(a.n):
                F.step()
            out[name] = F
        dp = [
            out["ab"].push()[d] - out["a"].push()[d] - out["b"].push()[d]
            for d in range(3)
        ]
        dC = [out["ab"].C[d] - out["a"].C[d] - out["b"].C[d] for d in range(3)]
        es = 0.5 * sum(
            float((dp[d].astype(float) ** 2).sum() + (dC[d].astype(float) ** 2).sum())
            for d in range(3)
        )
        nz = sum(int((dC[d] != 0).sum()) for d in range(3))
        print(
            f"  K {K}: scattered share {es / e0:.3e} ({nz} faces differ), max |difference| "
            f"{max(int(np.abs(x).max()) for x in dC + dp)} counts",
            flush=True,
        )


def carry(a):
    Lx, Lt = a.Lx, a.Lt
    sh = (Lx, Lt, Lt)
    rng = np.random.default_rng(a.seed)
    print(
        f"carry: circulation band across x (K {a.K}), box {sh}; carriers at random sites relax local push by sigma {a.sigma} "
        f"(conduction), store capacity {a.cap if a.cap >= 0 else 'unlimited'} (full -> reject, and release a quarter of the store "
        f"when idle)",
        flush=True,
    )
    for d in [float(x) for x in a.ds.split(",")]:
        F = Field(sh, a.N)
        if d > 0:
            mask = rng.random(sh) < 1 / d**3
            F.carriers(mask, a.sigma, None if a.cap < 0 else a.cap)
        A0 = band(sh, 0, a.K, a.w, Lx / 2)
        launch(F, A0)
        e0 = F.energy()
        x = np.arange(Lx)
        line = []
        for k in range(1, a.n + 1):
            F.step()
            if k % 100 == 0:
                e = F.edens().sum(axis=(1, 2))
                right = e.copy()
                right[: Lx // 2] = 0
                pk = int(np.argmax(right))
                lo, hi = pk - 20, pk + 20
                inpulse = e[max(lo, 0) : hi].sum()
                held = (
                    0.0
                    if F.car is None
                    else 0.5
                    * sum(
                        float((F.store[q].astype(float) ** 2).sum()) for q in range(3)
                    )
                )
                line.append(f"{k}: pulse {inpulse / (e0 / 2):.3f}")
        nc = 0 if F.car is None else int(F.car.sum())
        print(
            f"  d {d} ({nc} carriers, {nc / np.prod(sh):.1e}): right-half pulse energy share "
            + ", ".join(line),
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode")
    ap.add_argument("--m", type=int, default=64)
    ap.add_argument("--N", type=int, default=100000)
    ap.add_argument("--K", type=int, default=2000)
    ap.add_argument("--Ks", default="300,1000,3000,10000")
    ap.add_argument("--w", type=float, default=6.0)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--Lx", type=int, default=1024)
    ap.add_argument("--Lt", type=int, default=8)
    ap.add_argument("--ds", default="0,8,6,4")
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--cap", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    t0 = time.time()
    {"iso": iso, "cross": cross, "carry": carry}[a.mode](a)
    print(f"  {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
