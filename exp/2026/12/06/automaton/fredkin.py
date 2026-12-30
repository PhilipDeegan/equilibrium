import argparse
import time

import numpy as np

SQ_SHIFTS = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
HEX_A = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
HEX_B = [(-a, -b, -c) for a, b, c in HEX_A]


def counts(A, B, ax):
    ca = np.zeros(A.shape, np.uint8)
    cb = np.zeros(B.shape, np.uint8)
    for s in SQ_SHIFTS:
        ca += np.roll(A, s, axis=ax)
        cb += np.roll(B, s, axis=ax)
    for s in HEX_A:
        ca += np.roll(B, s, axis=ax)
    for s in HEX_B:
        cb += np.roll(A, s, axis=ax)
    return ca, cb


def seeds(n, rng, count):
    out = []
    pts = [
        (x, y, z)
        for x in range(-2, 3)
        for y in range(-2, 3)
        for z in range(-2, 3)
        if x * x + y * y + z * z <= 6 and (x % 2 == y % 2 == z % 2)
    ]
    for k in range(count):
        size = rng.integers(3, 8)
        pick = rng.choice(len(pts), size=size, replace=False)
        A = np.zeros((n, n, n), np.uint8)
        B = np.zeros((n, n, n), np.uint8)
        for p in pick:
            x, y, z = pts[p]
            if x % 2 == 0:
                A[x // 2 % n, y // 2 % n, z // 2 % n] = 1
            else:
                B[(x - 1) // 2 % n, (y - 1) // 2 % n, (z - 1) // 2 % n] = 1
        prev = (A.copy(), B.copy()) if k % 2 else (np.zeros_like(A), np.zeros_like(B))
        out.append((prev, (A, B)))
    return out


def batch_filter(rules, seed, n, T, cap):
    lut = ((rules[:, None] >> np.arange(15)) & 1).astype(np.uint8)
    (pa, pb), (ca, cb) = seed
    R = len(rules)
    PA = np.repeat(pa[None], R, 0)
    PB = np.repeat(pb[None], R, 0)
    CA = np.repeat(ca[None], R, 0)
    CB = np.repeat(cb[None], R, 0)
    alive = np.arange(R)
    ax = (1, 2, 3)
    for t in range(T):
        na, nb = counts(CA, CB, ax)
        l = lut[alive] if len(alive) != R else lut
        fa = np.take_along_axis(l, na.reshape(len(alive), -1), 1).reshape(na.shape)
        fb = np.take_along_axis(l, nb.reshape(len(alive), -1), 1).reshape(nb.shape)
        NA, NB = fa ^ PA, fb ^ PB
        PA, PB, CA, CB = CA, CB, NA, NB
        pop = CA.reshape(len(alive), -1).sum(1) + CB.reshape(len(alive), -1).sum(1)
        keep = pop <= cap
        if not keep.all():
            alive, PA, PB, CA, CB = alive[keep], PA[keep], PB[keep], CA[keep], CB[keep]
            lut = lut if len(alive) else lut
            if len(alive) == 0:
                break
        if len(alive) != R:
            lut_full = ((rules[:, None] >> np.arange(15)) & 1).astype(np.uint8)
            lut = lut_full
            R = -1
    return rules[alive]


def sites(A, B):
    a = np.argwhere(A) * 2
    b = np.argwhere(B) * 2 + 1
    return np.concatenate([a, b]) if len(a) or len(b) else np.zeros((0, 3), int)


def canon(state, n):
    m = 2 * n
    tagged = []
    for tag, (A, B) in enumerate(state):
        for p in sites(A, B):
            tagged.append((tag, *p))
    tagged = np.array(tagged)
    anchors = (
        tagged[tagged[:, 0] == 1][:, 1:] if (tagged[:, 0] == 1).any() else tagged[:, 1:]
    )
    best = None
    for a in anchors:
        rel = tagged.copy()
        rel[:, 1:] = (rel[:, 1:] - a) % m
        key = tuple(map(tuple, rel[np.lexsort(rel.T[::-1])]))
        if best is None or key < best[0]:
            best = (key, a)
    return best


def exact(rule, seed, n, T, cap):
    lut = ((rule >> np.arange(15)) & 1).astype(np.uint8)
    (PA, PB), (CA, CB) = seed
    ax = (0, 1, 2)
    seen = {}
    flips = [0]
    for t in range(T):
        key, a = canon(((PA, PB), (CA, CB)), n)
        if key in seen:
            t0, a0 = seen[key]
            d = (a - a0 + n) % (2 * n) - n
            return dict(
                P=t - t0,
                d=d,
                K=flips[t] - flips[t0],
                pop=int(CA.sum() + CB.sum()),
                t0=t0,
            )
        seen[key] = (t, a)
        na, nb = counts(CA, CB, ax)
        NA, NB = lut[na] ^ PA, lut[nb] ^ PB
        flips.append(flips[-1] + int((NA != CA).sum() + (NB != CB).sum()))
        PA, PB, CA, CB = CA, CB, NA, NB
        if CA.sum() + CB.sum() > cap:
            return None
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--T", type=int, default=256)
    ap.add_argument("--T2", type=int, default=4096)
    ap.add_argument("--cap", type=int, default=48)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    rules = np.arange(0, 1 << 15, 2)
    print(
        f"second-order totalistic rules with f(0)=0: {len(rules)}; box {args.n}^3 x 2 sublattices; "
        f"cap {args.cap} live cells; filter {args.T} ticks, exact {args.T2}",
        flush=True,
    )
    t0 = time.time()
    found = []
    for k, seed in enumerate(seeds(args.n, rng, args.seeds)):
        surv = batch_filter(rules, seed, args.n, args.T, args.cap)
        movers = inplace = 0
        for r in surv:
            res = exact(int(r), seed, args.n, args.T2, args.cap)
            if res is None:
                continue
            if np.any(res["d"] != 0):
                movers += 1
                found.append((int(r), k, res))
            else:
                inplace += 1
        print(
            f"seed {k} ({'prev=cur' if k % 2 else 'prev=0'}, {int(seed[1][0].sum() + seed[1][1].sum())} cells): "
            f"compact after {args.T} ticks {len(surv)}, recurring in place {inplace}, shifted {movers}; "
            f"{time.time() - t0:.0f}s",
            flush=True,
        )
    print(f"shifted recurrences: {len(found)}", flush=True)
    for r, k, res in sorted(found, key=lambda x: (x[2]["P"], x[0]))[:60]:
        born = [i for i in range(15) if r >> i & 1]
        speed = np.linalg.norm(res["d"]) / 2 / res["P"]
        print(
            f"  rule f=1 at counts {born} seed {k}: period {res['P']} shift {tuple(int(x) for x in res['d'])} "
            f"speed {speed:.3f} cells/tick, switches per period {res['K']}, pop {res['pop']}, onset {res['t0']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
