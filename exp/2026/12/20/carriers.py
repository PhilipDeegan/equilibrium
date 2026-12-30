import argparse
import time

import numpy as np
from costly import choose
from saha import SCAT
from tokens import propagate, xmom
from tokstream import piston

VEC = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
MOM = (
    np.array(
        [[sum(VEC[i] for i in range(6) if (s >> i) & 1)] for s in range(64)]
    ).reshape(64, 3)
    if False
    else np.array(
        [
            sum((VEC[i] for i in range(6) if (s >> i) & 1), np.zeros(3, int))
            for s in range(64)
        ]
    )
)
SINV = np.zeros(64, dtype=np.uint8)
SINV[SCAT] = np.arange(64, dtype=np.uint8)


class Field:
    def __init__(self, S, idx, cap):
        self.S = S
        self.idx = idx
        self.cap = cap
        self.P = np.zeros((len(idx), 3), dtype=np.int64)

    def step(self):
        S = self.S
        calm = choose(S).ravel()
        s = S.ravel()[self.idx]
        opts = np.stack([s, SCAT[s], SINV[s]], axis=1)
        dP = MOM[s][:, None, :] - MOM[opts]
        newP = self.P[:, None, :] + dP
        size = np.abs(newP).sum(-1)
        cur = np.abs(self.P).sum(-1)
        if self.cap is None:
            pick = np.ones(len(s), dtype=np.int64)
        else:
            capture_ok = size[:, 1] <= self.cap
            pick = np.where(capture_ok, 1, np.argmin(size, axis=1))
        rows = np.arange(len(s))
        calm[self.idx] = opts[rows, pick]
        self.P = newP[rows, pick]
        self.S = propagate(calm.reshape(S.shape))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Lx", type=int, default=1536)
    ap.add_argument("--Lt", type=int, default=32)
    ap.add_argument("--p", type=float, default=0.3)
    ap.add_argument("--d", type=float, default=8)
    ap.add_argument("--cap", type=int, default=-1)
    ap.add_argument("--settle", type=int, default=600)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--x0", type=int, default=20)
    ap.add_argument("--w", type=int, default=4)
    ap.add_argument("--win", type=int, default=16)
    a = ap.parse_args()
    sh = (a.Lx, a.Lt, a.Lt)
    t0 = time.time()
    rng = np.random.default_rng(a.seed)
    bits = rng.random(sh + (6,)) < a.p
    S = np.zeros(sh, dtype=np.uint8)
    for i in range(6):
        S |= bits[..., i].astype(np.uint8) << i
    nsite = S.size
    nc = int(round(nsite / a.d**3))
    idx = np.sort(rng.choice(nsite, nc, replace=False))
    cap = None if a.cap < 0 else a.cap
    F = Field(S, idx, cap)
    for _ in range(a.settle):
        F.step()
    G = Field(F.S.copy(), idx, cap)
    G.P = F.P.copy()
    X1 = np.zeros(sh, dtype=bool)
    X1[a.x0 : a.x0 + a.w] = True
    moved = piston(F.S, X1, True)
    p0 = int(xmom(F.S).sum() - xmom(G.S).sum())
    print(
        f"carriers: costly background fill {a.p}, {nc} carriers at random sites (density {nc / nsite:.2e}, mean spacing {a.d}), "
        f"capacity {'unlimited' if cap is None else cap} (capture = turn tokens one step along the direction cycle; at capacity "
        f"release or reject, whichever lowers the store); settled {a.settle}; pulse {moved} tokens turned, extra x-push {p0}; "
        f"{time.time() - t0:.0f} s",
        flush=True,
    )
    for k in range(1, a.n + 1):
        F.step()
        G.step()
        if k % 100 == 0 or k == 50:
            dp = xmom(F.S).sum(axis=(1, 2)).astype(float) - xmom(G.S).sum(axis=(1, 2))
            front = (a.x0 + a.w // 2 + k) % a.Lx
            win = np.arange(front - a.win, front + a.win + 1) % a.Lx
            held = int(F.P[:, 0].sum() - G.P[:, 0].sum())
            print(
                f"  step {k}: front {dp[win].sum() / p0:.4f}, in tokens elsewhere {(dp.sum() - dp[win].sum()) / p0:.4f}, held by "
                f"carriers {held / p0:.4f}, total {(dp.sum() + held) / p0:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
