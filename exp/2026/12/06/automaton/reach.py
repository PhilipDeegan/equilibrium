import argparse
import itertools
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

HEX = [np.array(d) for d in itertools.product((-1, 1), repeat=3)]
COL = np.array((1, 1, 1))


def run(n, side, d, bg="columnar", seed=0):
    s = 2 * n
    ev = np.array(list(itertools.product(range(0, s, 2), repeat=3)))
    m = len(ev)
    eidx = (
        lambda p: ((p[..., 0] % s) // 2 * n + (p[..., 1] % s) // 2) * n
        + (p[..., 2] % s) // 2
    )
    oidx = lambda q: eidx(q - 1)
    c = np.full(3, n if n % 2 == 0 else n - 1)
    block = np.array(
        [c + 2 * np.array(o) for o in itertools.product(range(side), repeat=3)]
    )
    if bg == "columnar":
        background = oidx(ev + COL)
        forced_e = eidx(block)
        forced_o = oidx(block + d)
        fe, fo = set(forced_e.tolist()), set(forced_o.tolist())
    else:
        rng = np.random.default_rng(seed)
        br, bc = [], []
        for h in HEX:
            br.append(np.arange(m))
            bc.append(oidx(ev + h))
        br, bc = np.concatenate(br), np.concatenate(bc)
        gb = csr_matrix((1.0 + rng.random(len(br)), (br, bc)), shape=(m, m))
        rr, cc = min_weight_full_bipartite_matching(gb)
        background = np.empty(m, dtype=int)
        background[rr] = cc
    present = background[eidx(block)] == oidx(block + d)
    block = block[~present]
    if len(block) == 0:
        return None
    forced_e = eidx(block)
    forced_o = oidx(block + d)
    fe, fo = set(forced_e.tolist()), set(forced_o.tolist())
    rows, cols, w = [], [], []
    for h in HEX:
        q = oidx(ev + h)
        for i in range(m):
            if i in fe or q[i] in fo:
                continue
            rows.append(i)
            cols.append(q[i])
            w.append(1.0 if background[i] == q[i] else 2.0)
    g = csr_matrix((w, (rows, cols)), shape=(m, m))
    keep_r = np.array([i for i in range(m) if i not in fe])
    keep_c = np.array([j for j in range(m) if j not in fo])
    sub = g[keep_r][:, keep_c]
    r, cidx = min_weight_full_bipartite_matching(sub)
    partner = np.full(m, -1)
    partner[keep_r[r]] = keep_c[cidx]
    partner[forced_e] = forced_o
    changed = np.flatnonzero(partner != background)
    opos = lambda j: np.stack(np.unravel_index(j, (n, n, n)), axis=-1) * 2 + 1
    allcells = np.unique(
        np.concatenate(
            [ev[changed], opos(background[changed]), opos(partner[changed])]
        ),
        axis=0,
    )
    blockcells = np.concatenate([block, block + d])
    dist = (
        np.min(
            np.linalg.norm(
                ((allcells[:, None, :] - blockcells[None, :, :]) + n) % s - n, axis=2
            ),
            axis=1,
        )
        / 2
    )
    return len(block), len(changed), allcells, dist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--sides", default="1,2,3,4")
    ap.add_argument("--bg", default="columnar")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    for name, d in (
        ("(1,1,-1)", np.array((1, 1, -1))),
        ("(-1,-1,-1)", np.array((-1, -1, -1))),
    ):
        for side in map(int, args.sides.split(",")):
            t0 = time.time()
            res = run(args.n, side, d, args.bg, args.seed)
            if res is None:
                print(
                    f"bg {args.bg} n={args.n} junction {name} block {side}^3: already in background, skipped",
                    flush=True,
                )
                continue
            N, nch, cells, dist = res
            hist = np.bincount(np.ceil(dist).astype(int))
            print(
                f"bg {args.bg} n={args.n} junction {name} block {side}^3 forced N={N}: pairs changed {nch} (beyond the N forced: {nch - N}), "
                f"cells involved {len(cells)}, max distance from block {dist.max():.2f} cells, "
                f"cells per layer {hist.tolist()}  {time.time() - t0:.1f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
