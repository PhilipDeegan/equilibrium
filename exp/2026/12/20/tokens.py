import argparse
import time

import numpy as np

DIRS = [(0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1)]


def build_tables():
    fwd = np.arange(64, dtype=np.uint8)
    for s in range(64):
        b = [(s >> i) & 1 for i in range(6)]
        pairs = [b[0] and b[1], b[2] and b[3], b[4] and b[5]]
        single = [b[0] ^ b[1], b[2] ^ b[3], b[4] ^ b[5]]
        if sum(single) == 0 and sum(pairs) in (1, 2):
            p = pairs
            q = [p[2], p[0], p[1]]
            t = 0
            for k in range(3):
                if q[k]:
                    t |= 3 << (2 * k)
            fwd[s] = t
    inv = np.zeros(64, dtype=np.uint8)
    inv[fwd] = np.arange(64, dtype=np.uint8)
    assert np.array_equal(np.sort(fwd), np.arange(64))
    return fwd, inv


FWD, INV = build_tables()


def propagate(S, sign=1):
    out = np.zeros_like(S)
    for i, (ax, dr) in enumerate(DIRS):
        bit = (S >> i) & 1
        out |= np.roll(bit, sign * dr, ax) << i
    return out


def step(S):
    return propagate(FWD[S])


def back(S):
    return INV[propagate(S, -1)]


def counts(S):
    c = np.zeros(S.shape, dtype=np.int16)
    for i in range(6):
        c += (S >> i) & 1
    return c


def xmom(S):
    return (S & 1).astype(np.int16) - ((S >> 1) & 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Lx", type=int, default=256)
    ap.add_argument("--Lt", type=int, default=32)
    ap.add_argument("--p", type=float, default=0.3)
    ap.add_argument("--add", default="0.1,0.3,1.0")
    ap.add_argument("--w", type=int, default=8)
    ap.add_argument("--x0", type=int, default=40)
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    sh = (a.Lx, a.Lt, a.Lt)
    rng = np.random.default_rng(a.seed)
    bits = rng.random(sh + (6,)) < a.p
    bg = np.zeros(sh, dtype=np.uint8)
    for i in range(6):
        bg |= bits[..., i].astype(np.uint8) << i
    print(
        f"tokens: whole tokens on 6 links per site (box {sh}), each step = local reversible exchange (head-on pairs turn to the "
        f"next axis, count and push kept) then every token hops one site; background fill {a.p} per link (seeded "
        f"arrangement {a.seed}); pulse = extra +x tokens in a slab of width {a.w} at x {a.x0}; {a.n} steps",
        flush=True,
    )
    t0 = time.time()
    B = bg.copy()
    snaps_b = {}
    marks = [0, a.n // 4, a.n // 2, 3 * a.n // 4, a.n]
    for k in range(a.n + 1):
        if k in marks:
            snaps_b[k] = (counts(B).sum(axis=(1, 2)), xmom(B).sum(axis=(1, 2)))
        if k < a.n:
            B = step(B)
    R = B.copy()
    for k in range(a.n):
        R = back(R)
    print(
        f"  background alone: stepped back to the exact start: {np.array_equal(R, bg)}; {time.time() - t0:.0f} s",
        flush=True,
    )
    xs = np.arange(a.Lx)
    plane = a.Lt * a.Lt
    for add in [float(s) for s in a.add.split(",")]:
        S = bg.copy()
        sl = slice(a.x0, a.x0 + a.w)
        put = (rng.random((a.w, a.Lt, a.Lt)) < add) & (((S[sl] >> 0) & 1) == 0)
        S[sl] |= put.astype(np.uint8)
        extra = int(put.sum())
        print(
            f"  pulse: {extra} extra tokens ({extra / (a.w * plane):.3f} per site in the slab, background {6 * a.p:.2f} per site)",
            flush=True,
        )
        for k in range(a.n + 1):
            if k in marks:
                dc = counts(S).sum(axis=(1, 2)) - snaps_b[k][0]
                dm = xmom(S).sum(axis=(1, 2)) - snaps_b[k][1]
                tot = dc.sum()
                pos = (dc * xs).sum() / max(tot, 1)
                pk = int(np.argmax(dc))
                wid = np.sqrt(max((dc * (xs - pos) ** 2).sum() / max(tot, 1), 0))
                front = xs[dc > 0.2 * dc.max()].max() if dc.max() > 0 else 0
                print(
                    f"    step {k}: extra tokens {tot}, extra x-push {dm.sum()}, centre {pos:.1f}, peak at {pk} "
                    f"(height {dc.max()} per plane of {plane}), front {front}, spread {wid:.1f}",
                    flush=True,
                )
            if k < a.n:
                S = step(S)
        dc = counts(S).sum(axis=(1, 2)) - snaps_b[a.n][0]
        prof = " ".join(f"{int(v)}" for v in dc[::8])
        print(f"    final extra tokens per plane, every 8th plane: {prof}", flush=True)


if __name__ == "__main__":
    main()
