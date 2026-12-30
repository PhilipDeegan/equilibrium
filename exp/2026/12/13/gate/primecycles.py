import argparse
import itertools
import time

import numpy as np

HEX_E = [(a, b, c) for a in (0, -1) for b in (0, -1) for c in (0, -1)]
HEX_O = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]


def r(a, o):
    return np.roll(a, shift=(-o[0], -o[1], -o[2]), axis=(1, 2, 3))


def neg(o):
    return tuple(-x for x in o)


def alike(X0, X1, k):
    if k == 0:
        return sum((r(X1, o) == X0) for o in HEX_E).astype(np.int8)
    return sum((r(X0, o) == X1) for o in HEX_O).astype(np.int8)


def step(X0, X1, n, F0=None, F1=None):
    i = np.indices((n,) * 3)
    for t in range(64):
        o = HEX_E[t % 8]
        c = (t // 8) % 8
        sel = (
            ((i[0] % 2) == (c >> 2 & 1))
            & ((i[1] % 2) == (c >> 1 & 1))
            & ((i[2] % 2) == (c & 1))
        )
        sb = r(X1, o)
        ab = r(alike(X0, X1, 1), o)
        a0 = alike(X0, X1, 0)
        ok = sel[None] & (X0 != sb) & (a0.astype(int) + ab == 7)
        if F0 is not None:
            ok &= ~F0[None] & ~r(F1[None], o)
        old = X0.copy()
        X0 = np.where(ok, sb, X0)
        X1 = r(np.where(ok, old, sb), neg(o))
    return X0, X1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--m", type=int, default=2)
    ap.add_argument("--frozen", type=int, default=0)
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    n, m = a.n, a.m
    L = 2 * n**3
    t0 = time.time()
    combos = np.array(list(itertools.combinations(range(L), m)), dtype=np.int64)
    C = len(combos)
    X = np.zeros((C, L), bool)
    X[np.arange(C)[:, None], combos] = True
    key0 = (combos * (L ** np.arange(m))[None]).sum(1)
    X0 = X[:, : n**3].reshape(C, n, n, n)
    X1 = X[:, n**3 :].reshape(C, n, n, n)
    energy = (8 - alike(X0, X1, 0).astype(int)).reshape(C, -1).sum(1)
    F0 = F1 = None
    if a.frozen:
        fr = np.random.default_rng(a.seed).choice(L, a.frozen, replace=False)
        F = np.zeros(L, bool)
        F[fr] = True
        F0, F1 = F[: n**3].reshape(n, n, n), F[n**3 :].reshape(n, n, n)
    Y0, Y1 = step(X0, X1, n, F0, F1)
    Y = np.concatenate([Y0.reshape(C, -1), Y1.reshape(C, -1)], 1)
    assert (Y.sum(1) == m).all()
    pos = np.sort(np.nonzero(Y)[1].reshape(C, m), 1)
    key1 = (pos * (L ** np.arange(m))[None]).sum(1)
    order = np.argsort(key0)
    perm = order[np.searchsorted(key0[order], key1)]
    assert len(np.unique(perm)) == C
    e2 = (8 - alike(Y0, Y1, 0).astype(int)).reshape(C, -1).sum(1)
    assert (e2 == energy).all()
    seen = np.zeros(C, bool)
    cyc = []
    for s in range(C):
        if seen[s]:
            continue
        length, x = 0, s
        while not seen[x]:
            seen[x] = True
            x = perm[x]
            length += 1
        cyc.append((s, length))
    starts = np.array([s for s, _ in cyc])
    lens = np.array([l for _, l in cyc])
    print(
        f"n {n} ({L} cells), m {m} minority, {a.frozen} frozen cells (seed {a.seed}): {C} configurations, bijective, count and energy conserved | {time.time() - t0:.0f}s"
    )
    print(
        "  energy sector | size N | cycles (random perm: ln N + 0.577) | largest cycle / N (random: 0.624) | fixed points | longest periods"
    )
    for E in np.unique(energy):
        sec = energy[starts] == E
        l = np.sort(lens[sec])[::-1]
        N = l.sum()
        print(
            f"    E {E:3d} | {N:7d} | {len(l):6d} ({np.log(N) + 0.5772:6.2f}) | {l[0] / N:.3f} | {(l == 1).sum():6d} | "
            + " ".join(str(x) for x in l[:6])
        )
    l = lens
    print(
        f"  all sectors: {len(l)} cycles; period of the whole map = lcm of cycle lengths has prime factors "
        + str(
            sorted(
                set(
                    p
                    for x in np.unique(l)
                    for p in range(2, int(x) + 1)
                    if x % p == 0 and all(p % q for q in range(2, int(p**0.5) + 1))
                )
            )
        )
    )


if __name__ == "__main__":
    main()
