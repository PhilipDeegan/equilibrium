import argparse
import json
import time

import numpy as np
from scipy import ndimage

from weighted import hs_counts


def step(table, P, C):
    ha, sa, hb, sb = hs_counts(C[0], C[1])
    NA = table[C[0], ha, sa] ^ P[0]
    NB = table[C[1], hb, sb] ^ P[1]
    return C, (NA, NB)


def doubled(A, B):
    n = A.shape[0]
    g = np.zeros((2 * n, 2 * n, 2 * n), bool)
    g[0::2, 0::2, 0::2] = A
    g[1::2, 1::2, 1::2] = B
    return g


def blobs(A, B):
    g = ndimage.binary_dilation(doubled(A, B), np.ones((3, 3, 3), bool))
    lab, k = ndimage.label(g, np.ones((3, 3, 3), bool))
    if k == 0:
        return np.zeros((0, 3)), np.zeros(0)
    idx = np.arange(1, k + 1)
    com = np.array(ndimage.center_of_mass(g, lab, idx)) / 2
    size = ndimage.sum(g, lab, idx)
    return com, size


def evaluate(table, n=20, rho=0.04, burn=150, win=8, nwin=6, seed=0):
    rng = np.random.default_rng(seed)
    P = tuple((rng.random((n, n, n)) < rho).astype(np.uint8) for _ in range(2))
    C = tuple((rng.random((n, n, n)) < rho).astype(np.uint8) for _ in range(2))
    for _ in range(burn):
        P, C = step(table, P, C)
    act = []
    snaps = []
    for t in range(win * nwin + 1):
        Pn, Cn = step(table, P, C)
        act.append(float((Cn[0] != C[0]).mean() + (Cn[1] != C[1]).mean()) / 2)
        P, C = Pn, Cn
        if t % win == 0:
            snaps.append(blobs(C[0] | P[0], C[1] | P[1]))
    a = float(np.mean(act))
    if a < 1e-3 or a > 0.2:
        return 0.0, dict(activity=a, movers=0, blobs=0)
    tracks = []
    com0, size0 = snaps[0]
    for i in range(len(com0)):
        if not 4 <= size0[i] <= 400:
            continue
        pos, sz, path = com0[i], size0[i], [com0[i]]
        ok = True
        for com, size in snaps[1:]:
            if len(com) == 0:
                ok = False
                break
            d = (com - pos + n / 2) % n - n / 2
            dist = np.linalg.norm(d, axis=1)
            cand = np.flatnonzero(
                (dist <= win + 1.5) & (np.abs(size - sz) <= 0.3 * sz + 2)
            )
            if len(cand) != 1:
                ok = False
                break
            j = cand[0]
            path.append(path[-1] + d[j])
            pos, sz = com[j], size[j]
        if ok:
            tracks.append(np.array(path))
    movers = 0
    speeds = []
    for p in tracks:
        net = np.linalg.norm(p[-1] - p[0])
        steps = np.diff(p, axis=0)
        if net >= 4 and np.all(steps @ (p[-1] - p[0]) > 0):
            movers += 1
            speeds.append(net / (win * nwin))
    score = movers + 0.1 * len(tracks)
    return score, dict(
        activity=a,
        movers=movers,
        persistent=len(tracks),
        blobs=len(com0),
        speeds=[round(s, 3) for s in speeds[:6]],
    )


def random_table(rng, p):
    t = (rng.random((2, 9, 7)) < p).astype(np.uint8)
    t[0, 0, 0] = 0
    return t


def mutate(t, rng, k):
    t = t.copy()
    for _ in range(k):
        t[rng.integers(2), rng.integers(9), rng.integers(7)] ^= 1
    t[0, 0, 0] = 0
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", type=int, default=96)
    ap.add_argument("--gens", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="evolve_best.json")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    pop = [random_table(rng, rng.uniform(0.05, 0.5)) for _ in range(args.pop)]
    t0 = time.time()
    best_all = []
    for g in range(args.gens):
        scored = []
        for t in pop:
            s, info = evaluate(t)
            scored.append((s, info, t))
        scored.sort(key=lambda x: -x[0])
        top = scored[: max(4, args.pop // 5)]
        acts = [x[1]["activity"] for x in scored]
        print(
            f"gen {g:2d}: best score {top[0][0]:.1f} {top[0][1]}; with movers "
            f"{sum(1 for x in scored if x[1].get('movers', 0) > 0)}/{len(scored)}; "
            f"activity median {np.median(acts):.3f}; {time.time() - t0:.0f}s",
            flush=True,
        )
        best_all += [
            (x[0], x[1], x[2].tolist()) for x in top if x[1].get("movers", 0) > 0
        ]
        pop = [x[2] for x in top]
        while len(pop) < args.pop:
            parent = top[rng.integers(len(top))][2]
            if rng.random() < 0.3:
                other = top[rng.integers(len(top))][2]
                mask = rng.random(parent.shape) < 0.5
                child = np.where(mask, parent, other).astype(np.uint8)
                child[0, 0, 0] = 0
            else:
                child = mutate(parent, rng, rng.integers(1, 5))
            pop.append(child)
    best_all.sort(key=lambda x: -x[0])
    with open(args.out, "w") as f:
        json.dump([dict(score=s, info=i, table=t) for s, i, t in best_all[:50]], f)
    print(f"saved {min(50, len(best_all))} mover rules to {args.out}", flush=True)


if __name__ == "__main__":
    main()
