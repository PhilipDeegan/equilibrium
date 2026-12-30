import argparse

import numpy as np
from tokens import counts, propagate

VEC = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])


def build_classes():
    key = {}
    for s in range(64):
        b = np.array([(s >> i) & 1 for i in range(6)])
        k = (int(b.sum()), tuple(int(v) for v in (b @ VEC)))
        key.setdefault(k, []).append(s)
    cand = np.zeros((64, 3), dtype=np.uint8)
    ncand = np.zeros(64, dtype=np.int64)
    for members in key.values():
        for s in members:
            ms = [s] + [t for t in members if t != s]
            ncand[s] = len(ms)
            for j in range(3):
                cand[s, j] = ms[min(j, len(ms) - 1)]
    return cand, ncand


CAND, NCAND = build_classes()
BITS = np.array([[(s >> i) & 1 for i in range(6)] for s in range(64)], dtype=np.int16)


def neighbour_occupancy(S):
    m = np.zeros(S.shape + (6,), dtype=np.int16)
    for ax in range(3):
        for dr in (1, -1):
            nb = np.roll(S, dr, ax)
            m += BITS[nb]
    return m


def choose(S, force=False):
    m = neighbour_occupancy(S)
    j0 = 1 if force is True else 0
    best = CAND[S, j0]
    bscore = (BITS[best] * m).sum(-1)
    for j in (1, 2)[j0:]:
        c = CAND[S, j]
        sc = (BITS[c] * m).sum(-1)
        better = (sc >= bscore) & (c != best) if force == "tie" else sc > bscore
        best = np.where(better, c, best)
        bscore = np.where(better, sc, bscore)
    return best.astype(np.uint8)


def step_cost(S):
    return propagate(choose(S))


def step_xcost(S):
    return propagate(choose(S, True))


def step_tcost(S):
    return propagate(choose(S, "tie"))


def order_stats(S):
    same = 0
    for ax in range(3):
        same += (S == np.roll(S, 1, ax)).mean()
    return same / 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=48)
    ap.add_argument("--p", type=float, default=0.3)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--force", type=int, default=0)
    a = ap.parse_args()
    sh = (a.L, a.L, a.L)
    bits = np.random.default_rng(100).random(sh + (6,)) < a.p
    S = np.zeros(sh, dtype=np.uint8)
    for i in range(6):
        S |= bits[..., i].astype(np.uint8) << i
    c0 = int(counts(S).sum())
    print(
        f"costly ({('keep current on ties', 'must exchange when an alternative exists, direction chosen by neighbours', 'change on ties, keep only if strictly best')[a.force]}): same count and push per site, arrangement chosen to match the neighbours' occupied links (keep current on ties; "
        f"prior arrangement not recoverable); random start fill {a.p}/link, box {a.L}^3; multi-member classes "
        f"{int((NCAND > 1).sum())} of 64 states",
        flush=True,
    )
    prev = S.copy()
    for k in range(a.n + 1):
        if k in (0, 1, 2, 5, 10, 20, 50, 100, 200, 400) and k <= a.n:
            Cs = choose(S, {0: False, 1: True, 2: "tie"}[a.force])
            act = (Cs != S).mean()
            hist = np.bincount(S.ravel(), minlength=64)
            top = np.argsort(hist)[::-1][:4]
            print(
                f"  step {k}: tokens {int(counts(S).sum())} (start {c0}), sites rearranged this step {act:.4f}, neighbour sites "
                f"identical {order_stats(S):.4f}, top states "
                + ", ".join(f"{t:06b}:{hist[t] / S.size:.3f}" for t in top),
                flush=True,
            )
        S = (step_cost, step_xcost, step_tcost)[a.force](S)


if __name__ == "__main__":
    main()
