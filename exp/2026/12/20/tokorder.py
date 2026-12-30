import argparse

import numpy as np
from tokens import back, counts, step


def background(kind, sh, p, seed):
    Lx, Ly, Lz = sh
    X, Y, Z = np.meshgrid(np.arange(Lx), np.arange(Ly), np.arange(Lz), indexing="ij")
    S = np.zeros(sh, dtype=np.uint8)
    if kind == "random":
        bits = np.random.default_rng(seed).random(sh + (6,)) < p
        for i in range(6):
            S |= bits[..., i].astype(np.uint8) << i
    elif kind == "pair":
        S[:] = 0b001100
    elif kind == "twopair":
        S[:] = 0b111100
    elif kind == "check":
        S[(X + Y + Z) % 2 == 0] = 0b001100
    elif kind == "mixed":
        S[:] = np.where(
            (X + Y + Z) % 3 == 0,
            0b001100,
            np.where((X + Y + Z) % 3 == 1, 0b110000, 0b000011),
        ).astype(np.uint8)
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Lx", type=int, default=256)
    ap.add_argument("--Lt", type=int, default=32)
    ap.add_argument("--bg", default="pair")
    ap.add_argument("--p", type=float, default=0.3)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--w", type=int, default=8)
    ap.add_argument("--x0", type=int, default=40)
    ap.add_argument("--n", type=int, default=180)
    ap.add_argument("--sm", type=int, default=8)
    a = ap.parse_args()
    sh = (a.Lx, a.Lt, a.Lt)
    bg = background(a.bg, sh, a.p, 100)
    B = bg.copy()
    stat = True
    for k in range(6):
        B = step(B)
    stat = all(
        np.array_equal(counts(B).sum(axis=(1, 2)), counts(bg).sum(axis=(1, 2)))
        for _ in [0]
    )
    S = bg.copy()
    X, Y, Z = np.meshgrid(
        np.arange(a.Lx), np.arange(a.Lt), np.arange(a.Lt), indexing="ij"
    )
    sel = (
        (X >= a.x0) & (X < a.x0 + a.w) & (((Y + 2 * Z) % a.every) == 0) & ((S & 1) == 0)
    )
    S[sel] |= 1
    extra = int(sel.sum())
    plane = a.Lt * a.Lt
    print(
        f"tokorder: background '{a.bg}' ({counts(bg).mean():.2f} tokens/site; plane profile unchanged after 6 steps: {stat}); "
        f"pulse {extra} extra +x tokens ({extra / (a.w * plane):.3f}/site in an {a.w}-plane slab, every {a.every}th line); "
        f"difference to the background-alone run, smoothed over {a.sm} planes; rule sound speed 1/sqrt(3) = 0.577",
        flush=True,
    )
    B = bg.copy()
    S0 = S.copy()
    ker = np.ones(a.sm) / a.sm
    xs = np.arange(a.Lx)
    for k in range(1, a.n + 1):
        S = step(S)
        B = step(B)
        if k in (30, 60, 120, 180):
            d = counts(S).sum(axis=(1, 2)).astype(float) - counts(B).sum(axis=(1, 2))
            m = np.convolve(d, ker, mode="same")
            fwd = m.copy()
            fwd[: a.x0] = -np.inf
            pk = int(np.argmax(fwd))
            lo, hi = max(pk - 12, 0), min(pk + 12, a.Lx)
            changed = int((S != B).sum())
            print(
                f"  step {k}: forward peak at {pk} (speed {(pk - a.x0 - a.w / 2) / k:.3f}), height {m[pk]:.1f} per plane "
                f"({m[pk] / (extra / a.w):.2f} of the launch height), {m[lo:hi].sum() / extra:.2f} of the extra tokens within "
                f"+/-12 planes; sites differing from background {changed} ({changed / S.size:.3f})",
                flush=True,
            )
            print(
                "    every 8th plane: " + " ".join(f"{v:.0f}" for v in m[::8]),
                flush=True,
            )
    R = S
    for k in range(a.n):
        R = back(R)
    print(f"  stepped back to the exact start: {np.array_equal(R, S0)}", flush=True)


if __name__ == "__main__":
    main()
