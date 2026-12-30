import argparse
import itertools
import math
import time

import numpy as np

HEX = [(a, b, c) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
SQ = [(2, 0, 0), (-2, 0, 0), (0, 2, 0), (0, -2, 0), (0, 0, 2), (0, 0, -2)]
D = np.array(HEX + SQ)
ND = len(D)
NC = 1 << ND
DIR_INDEX = {tuple(v): i for i, v in enumerate(D)}
OPP = np.array([DIR_INDEX[tuple(-v)] for v in D])
POP = np.array([bin(c).count("1") for c in range(NC)])
BITS = (np.arange(NC)[:, None] >> np.arange(ND)) & 1


def group():
    mats = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((-1, 1), repeat=3):
            m = np.zeros((3, 3), dtype=int)
            for row, (col, s) in enumerate(zip(perm, signs)):
                m[row, col] = s
            mats.append(m)
    return np.array([[DIR_INDEX[tuple(m @ v)] for v in D] for m in mats])


def action(G):
    act = np.zeros((len(G), NC), dtype=np.int64)
    for g, perm in enumerate(G):
        for i in range(ND):
            act[g] |= BITS[:, i] << perm[i]
    return act


def orbits(act):
    rep = act.min(axis=0)
    reps = np.unique(rep)
    stab = {int(r): np.flatnonzero(act[:, r] == r) for r in reps}
    return rep, reps, stab


def candidates(act, r, stab_r):
    fixed = np.all(act[stab_r] == np.arange(NC), axis=0)
    t = np.flatnonzero(fixed & (POP == POP[r]))
    return t[t != r]


def rule_with(act, moves):
    R = np.arange(NC)
    for r, t in moves:
        R[act[:, r]] = act[:, t]
    return R


def setbit(c, i, v):
    return (c & ~(1 << i)) | (v << i)


def fire_a(R, ca, cb, d):
    na = R[ca]
    return na, setbit(cb, OPP[d], (na >> d) & 1)


def fire_b(R, ca, cb, d):
    nb = R[cb]
    return setbit(ca, d, (nb >> OPP[d]) & 1), nb


def b_configs(d, shared):
    return np.flatnonzero(BITS[:, OPP[d]] == shared)


def commutes(R, starts, b_sub=None, rng=None):
    for ca0 in starts:
        for d in range(ND):
            cb = b_configs(d, (ca0 >> d) & 1)
            if b_sub is not None:
                cb = rng.choice(cb, size=min(b_sub, len(cb)), replace=False)
            ca = np.full_like(cb, ca0)
            a1, b1 = fire_b(R, *fire_a(R, ca, cb, d), d)
            a2, b2 = fire_a(R, *fire_b(R, ca, cb, d), d)
            if np.any(a1 != a2) or np.any(b1 != b2):
                return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-pop", type=int, default=ND)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    G = group()
    act = action(G)
    rep, reps, stab = orbits(act)
    cands = {int(r): candidates(act, r, stab[int(r)]) for r in reps}
    nmoves = sum(len(c) for c in cands.values())
    log10_space = sum(math.log10(len(c) + 1) for c in cands.values())
    print(
        f"|O_h|={len(G)} configs={NC} orbits={len(reps)} single-orbit moves={nmoves} "
        f"rule space=10^{log10_space:.0f}",
        flush=True,
    )

    survivors = []
    tested = quick_dead = 0
    for r in reps:
        r = int(r)
        if POP[r] > args.max_pop:
            continue
        for t in cands[r]:
            t = int(t)
            tested += 1
            R = rule_with(act, [(r, t)])
            if not commutes(R, [r], args.quick, rng):
                quick_dead += 1
                continue
            if commutes(R, [r]):
                survivors.append((r, t))
        print(
            f"  pop {POP[r]:2d} orbit {r:5d} |orbit|={len(np.unique(act[:, r])):2d} "
            f"tested={tested} quick-dead={quick_dead} survivors={len(survivors)} "
            f"{time.time() - t0:.0f}s",
            flush=True,
        )

    print(f"single-orbit survivors: {len(survivors)} of {tested}", flush=True)
    for r, t in survivors:
        print(f"  {r:014b} -> {t:014b}  pop {POP[r]}", flush=True)

    pairs = []
    for (i, m1), (j, m2) in itertools.combinations(enumerate(survivors), 2):
        if rep[m1[0]] == rep[m2[0]]:
            continue
        R = rule_with(act, [m1, m2])
        if commutes(R, [m1[0], m2[0]], args.quick, rng) and commutes(R, [m1[0], m2[0]]):
            pairs.append((i, j))
    print(
        f"compatible survivor pairs: {len(pairs)}  {time.time() - t0:.0f}s", flush=True
    )


if __name__ == "__main__":
    main()
