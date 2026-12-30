import argparse
import time

import numpy as np
from costly import choose
from tokens import counts, propagate, xmom
from tokstream import piston

CYC = [0, 2, 4, 1, 3, 5]
NEXT = {CYC[i]: CYC[(i + 1) % 6] for i in range(6)}
SCAT = np.zeros(64, dtype=np.uint8)
for s_ in range(64):
    t = 0
    for i in range(6):
        if (s_ >> i) & 1:
            t |= 1 << NEXT[i]
    SCAT[s_] = t


def make_step(carrier, kind="choice"):
    def st(S):
        calm = choose(S)
        if carrier is None:
            return propagate(calm)
        act = choose(S, True) if kind == "choice" else SCAT[S]
        return propagate(np.where(carrier, act, calm).astype(np.uint8))

    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Lx", type=int, default=2048)
    ap.add_argument("--Lt", type=int, default=32)
    ap.add_argument("--p", type=float, default=0.3)
    ap.add_argument("--d", type=int, default=0)
    ap.add_argument("--settle", type=int, default=600)
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--x0", type=int, default=20)
    ap.add_argument("--w", type=int, default=4)
    ap.add_argument("--win", type=int, default=16)
    ap.add_argument("--kind", default="choice")
    ap.add_argument("--seed", type=int, default=100)
    a = ap.parse_args()
    sh = (a.Lx, a.Lt, a.Lt)
    t0 = time.time()
    bits = np.random.default_rng(a.seed).random(sh + (6,)) < a.p
    S = np.zeros(sh, dtype=np.uint8)
    for i in range(6):
        S |= bits[..., i].astype(np.uint8) << i
    carrier = None
    if a.d > 0:
        X, Y, Z = np.meshgrid(
            np.arange(a.Lx), np.arange(a.Lt), np.arange(a.Lt), indexing="ij"
        )
        carrier = (X % a.d == a.d // 2) & (Y % a.d == a.d // 2) & (Z % a.d == a.d // 2)
    st = make_step(carrier, a.kind)
    for _ in range(a.settle):
        S = st(S)
    act = (choose(S) != S).mean()
    B = S.copy()
    X1 = np.zeros(sh, dtype=bool)
    X1[a.x0 : a.x0 + a.w] = True
    moved = piston(S, X1, True)
    p0 = int(xmom(S).sum() - xmom(B).sum())
    nc = 0 if carrier is None else int(carrier.sum())
    print(
        f"saha: costly rule (keep current on ties) background fill {a.p}/link settled {a.settle} steps (still rearranging "
        f"{act:.5f} of sites/step); carriers ({'re-choose among same count and push' if a.kind == 'choice' else 'turn every token one step along a direction cycle, push change taken by the carrier'}) at spacing {a.d if a.d else 'none'} ({nc} sites, "
        f"{nc / S.size:.2e} of sites); pulse = {moved} tokens turned to +x in a {a.w}-plane slab, extra x-push {p0}; "
        f"front window +/-{a.win} planes about x0 + step; settle {time.time() - t0:.0f} s",
        flush=True,
    )
    xs = np.arange(a.Lx)
    for k in range(1, a.n + 1):
        S = st(S)
        B = st(B)
        if k in (50, 100, 200, 400, 700, 1000, 1500) or k % 100 == 0:
            dp = xmom(S).sum(axis=(1, 2)).astype(float) - xmom(B).sum(axis=(1, 2))
            dc = counts(S).sum(axis=(1, 2)).astype(float) - counts(B).sum(axis=(1, 2))
            front = (a.x0 + a.w // 2 + k) % a.Lx
            idx = (np.arange(front - a.win, front + a.win + 1)) % a.Lx
            pin = dp[idx].sum()
            diff_sites = int((S != B).sum())
            print(
                f"  step {k}: extra push in the front window {pin:.0f} of {p0} ({pin / p0:.4f}), total extra push {dp.sum():.0f}, "
                f"extra tokens total {dc.sum():.0f}, sites differing from the no-pulse run {diff_sites}; {time.time() - t0:.0f} s",
                flush=True,
            )


if __name__ == "__main__":
    main()
