import argparse
import time

import numpy as np
from ehlat import curl, curlT
from tokens import counts, propagate
from tokorder import background

VEC = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
MOM = np.array(
    [
        sum((VEC[i] for i in range(6) if (s >> i) & 1), np.zeros(3, int))
        for s in range(64)
    ]
)
CNT = np.array([bin(s).count("1") for s in range(64)])
SAME = CNT[:, None] == CNT[None, :]


def choose(S, g):
    s = S.ravel()
    t = MOM[s] + np.stack([g[d].ravel() for d in range(3)], axis=1)
    out = s.copy()
    best = ((MOM[s] - t) ** 2).sum(1)
    for c in range(64):
        ok = SAME[s, c]
        dist = ((MOM[c][None, :] - t) ** 2).sum(1)
        better = ok & (dist < best)
        out = np.where(better, c, out)
        best = np.where(better, dist, best)
    return out.reshape(S.shape).astype(np.uint8)


def push(S):
    P = MOM[S]
    return [P[..., d] for d in range(3)]


class Pair:
    def __init__(self, S, C, hop=True, cap=0):
        self.S = S
        self.C = C
        self.hop = hop
        self.cap = cap

    def step(self):
        if getattr(self, "debit", False):
            g = curlT(self.C)
            old = push(self.S)
            S = choose(self.S, [-x for x in g])
            new = push(S)
            dp = [new[d] - old[d] for d in range(3)]
            cd = curl(dp)
            p_ = curl(new)
            self.C = [self.C[d] - p_[d] for d in range(3)]
            if self.cap > 0:
                self.C = [np.clip(x, -self.cap, self.cap) for x in self.C]
            self.S = propagate(S) if self.hop else S
            return
        p = push(self.S)
        cp = curl(p)
        self.C = [self.C[d] - cp[d] for d in range(3)]
        if self.cap > 0:
            self.C = [np.clip(x, -self.cap, self.cap) for x in self.C]
        g = curlT(self.C)
        S = choose(self.S, [-x for x in g])
        self.S = propagate(S) if self.hop else S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Lx", type=int, default=256)
    ap.add_argument("--Lt", type=int, default=16)
    ap.add_argument("--p", type=float, default=0.3)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--w", type=int, default=8)
    ap.add_argument("--x0", type=int, default=60)
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--settle", type=int, default=100)
    ap.add_argument("--hop", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--cap", type=int, default=0)
    ap.add_argument("--bg", default="random")
    ap.add_argument("--debit", type=int, default=0)
    a = ap.parse_args()
    sh = (a.Lx, a.Lt, a.Lt)
    t0 = time.time()
    rng = np.random.default_rng(a.seed)
    S = background(a.bg, sh, a.p, a.seed)
    C = [np.zeros(sh, dtype=np.int64) for _ in range(3)]
    B = Pair(S, C, a.hop == 1, a.cap)
    cabs = []
    B.debit = a.debit == 1
    for _ in range(a.settle):
        B.step()
    cb = sum(np.abs(B.C[d]).mean() for d in range(3))
    A = Pair(B.S.copy(), [x.copy() for x in B.C], a.hop == 1, a.cap)
    A.debit = a.debit == 1
    A.C[2][a.x0 : a.x0 + a.w] += a.k
    if a.cap > 0:
        A.C[2] = np.clip(A.C[2], -a.cap, a.cap)
    tok0 = int(counts(A.S).sum())
    print(
        f"pairtok: tokens on links + integer circulation on faces; face circulation changes by minus the circulation of token push; "
        f"each site re-picks its arrangement (same count) toward the push change demanded by the surrounding circulation (ties keep); "
        f"hop {'on' if a.hop else 'off'}; circulation cap {a.cap if a.cap else 'none'}; box {sh}, background {a.bg} fill {a.p}, settled {a.settle} (background mean |circulation| {cb:.2f}); "
        f"launch: +{a.k} circulation (xy faces) in planes {a.x0}-{a.x0 + a.w - 1}; {time.time() - t0:.0f} s",
        flush=True,
    )
    xs = np.arange(a.Lx)
    for k in range(1, a.n + 1):
        A.step()
        B.step()
        if k in (1, 2, 5, 10, 20, 40, 60, 80, 100, 120):
            dC = (A.C[2] - B.C[2]).sum(axis=(1, 2)).astype(float)
            pa, pb = push(A.S), push(B.S)
            dPy = (pa[1] - pb[1]).sum(axis=(1, 2)).astype(float)
            w = np.abs(dC)
            tot = w.sum()
            pk = int(np.argmax(w))
            right = xs[w > 0.2 * w.max()].max() if tot > 0 else -1
            left = xs[w > 0.2 * w.max()].min() if tot > 0 else -1
            print(
                f"  step {k}: circulation difference total {dC.sum():.0f}, |.| {tot:.0f}, peak at {pk} ({w.max():.0f}), extent "
                f"{left}-{right}; y-push difference |.| {np.abs(dPy).sum():.0f}; tokens {int(counts(A.S).sum()) - tok0:+d}",
                flush=True,
            )
            if k in (20, 60, 120):
                print(
                    "    circulation diff every 8th plane: "
                    + " ".join(f"{v:.0f}" for v in dC[::8]),
                    flush=True,
                )
                print(
                    "    y-push diff every 8th plane:      "
                    + " ".join(f"{v:.0f}" for v in dPy[::8]),
                    flush=True,
                )


if __name__ == "__main__":
    main()
