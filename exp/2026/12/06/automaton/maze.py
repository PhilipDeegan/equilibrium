import argparse
import collections
import itertools
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

HEX = [(a, b, c) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
SQ = [(2, 0, 0), (-2, 0, 0), (0, 2, 0), (0, -2, 0), (0, 0, 2), (0, 0, -2)]
ORDER = [
    HEX[0],
    HEX[7],
    SQ[0],
    SQ[1],
    HEX[1],
    HEX[6],
    SQ[2],
    SQ[3],
    HEX[2],
    HEX[5],
    SQ[4],
    SQ[5],
    HEX[3],
    HEX[4],
]


def build(L, block, seed):
    pts = [
        p
        for p in itertools.product(range(2 * L), repeat=3)
        if p[0] % 2 == p[1] % 2 == p[2] % 2
    ]
    rng = np.random.default_rng(seed)
    open_ = [p for p in pts if rng.random() >= block]
    S, T = (0, 0, 0), (2 * L - 2, 2 * L - 2, 2 * L - 2)
    for p in (S, T):
        if p not in open_:
            open_.append(p)
    pos = set(open_)
    seen, q = {S}, collections.deque([S])
    while q:
        x = q.popleft()
        for d in ORDER:
            y = (x[0] + d[0], x[1] + d[1], x[2] + d[2])
            if y in pos and y not in seen:
                seen.add(y)
                q.append(y)
    assert T in seen
    cells = sorted(seen)
    idx = {p: i for i, p in enumerate(cells)}
    nbr = [
        [idx[y] for d in ORDER if (y := (p[0] + d[0], p[1] + d[1], p[2] + d[2])) in idx]
        for p in cells
    ]
    return cells, nbr, idx[S], idx[T]


def kirchhoff(nbr, s, t):
    n = len(nbr)
    rows = [i for i in range(n) for _ in nbr[i]]
    cols = [j for i in range(n) for j in nbr[i]]
    A = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    Lp = (
        csr_matrix(
            (np.array([len(x) for x in nbr], float), (range(n), range(n))), shape=(n, n)
        )
        - A
    )
    b = np.zeros(n)
    b[s], b[t] = 1.0, -1.0
    keep = np.array([i for i in range(n) if i != t])
    v = np.zeros(n)
    v[keep] = spsolve(Lp[keep][:, keep].tocsc(), b[keep])
    return v


def rotor(nbr, s, t, ntok, checkpoints):
    n = len(nbr)
    ptr = [0] * n
    flow = collections.Counter()
    visits = [0] * n
    reached = []
    steps = 0
    for k in range(1, ntok + 1):
        x = s
        while x != t:
            nb = nbr[x]
            y = nb[ptr[x]]
            ptr[x] = ptr[x] + 1 if ptr[x] + 1 < len(nb) else 0
            flow[(x, y)] += 1
            visits[x] += 1
            x = y
            steps += 1
        if k in checkpoints:
            reached.append((k, sum(1 for v in visits if v), steps))
    return flow, reached, steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=8)
    ap.add_argument("--block", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tokens", default="1,10,100,1000,4000")
    args = ap.parse_args()
    cells, nbr, s, t = build(args.L, args.block, args.seed)
    n = len(nbr)
    v = kirchhoff(nbr, s, t)
    edges = [(i, j) for i in range(n) for j in nbr[i] if i < j]
    I = np.array([v[i] - v[j] for i, j in edges])
    deg = np.array([len(x) for x in nbr])
    dead = np.array([abs(v[i] - v[j]) < 1e-9 for i, j in edges])
    print(
        f"maze: {n} open cells (connected), {len(edges)} faces, mean degree {deg.mean():.1f}, "
        f"faces with zero Kirchhoff current {dead.sum()}, R_eff(S,T) = {v[s]:.4f}",
        flush=True,
    )
    cps = sorted(map(int, args.tokens.split(",")))
    t0 = time.time()
    flow, reached, steps = rotor(nbr, s, t, cps[-1], set(cps))
    for k, nv, st in reached:
        print(
            f"  after {k:5d} tokens: cells visited {nv}/{n} ({nv / n:.0%}), steps {st}",
            flush=True,
        )
    N = cps[-1]
    f = np.array([(flow[(i, j)] - flow[(j, i)]) / N for i, j in edges])
    err = np.abs(f - I)
    big = np.abs(I) > 0.05
    print(
        f"  {N} tokens, {steps} steps, {time.time() - t0:.1f}s: max |net flow/N - I| = {err.max():.2e} "
        f"(1/N = {1 / N:.1e}); faces |I|>0.05: max rel err {(err[big] / np.abs(I[big])).max():.2e}",
        flush=True,
    )
    if dead.any():
        visited_dead = sum(
            1
            for (i, j), d in zip(edges, dead)
            if d and (flow[(i, j)] + flow[(j, i)]) > 0
        )
        print(
            f"  zero-current faces {dead.sum()}: crossed by tokens {visited_dead}, max |net flow| = "
            f"{np.abs(f[dead]).max() * N:.0f} tokens of {N}",
            flush=True,
        )
    diss_k = (I**2).sum()
    diss_r = (f**2).sum()
    print(
        f"  dissipation sum I^2: Kirchhoff {diss_k:.5f} (= R_eff {v[s]:.5f}), rotor flow {diss_r:.5f}",
        flush=True,
    )
    print(
        f"  mean steps per token {steps / N:.0f}; Kirchhoff commute-time estimate 2|E| R_eff = "
        f"{2 * len(edges) * v[s]:.0f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
