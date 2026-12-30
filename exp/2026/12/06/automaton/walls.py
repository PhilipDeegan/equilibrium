import argparse
import itertools

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

HEX = [np.array(d) for d in itertools.product((-1, 1), repeat=3)]
COLS = {
    "A": np.array((1, 1, 1)),
    "B": np.array((1, 1, -1)),
    "C": np.array((1, -1, 1)),
    "D": np.array((-1, 1, 1)),
}


def build(n, w, domains, axis):
    s = 2 * n
    ev = [p for p in itertools.product(range(0, s, 2), repeat=3)]
    od = [tuple(np.array(p) + 1) for p in ev]
    ei = {p: i for i, p in enumerate(ev)}
    oi = {p: i for i, p in enumerate(od)}
    wrap = lambda v: tuple(np.mod(v, s))
    dom = lambda p: domains[int(p[axis]) * len(domains) // s]
    claim = {}
    for p in ev:
        q = wrap(np.array(p) + COLS[dom(p)])
        claim.setdefault(q, []).append(p)
    bad_odd = {q for q in od if len(claim.get(q, [])) != 1}
    bad_even = {p for q in bad_odd for p in claim.get(q, [])}
    free_e, free_o = set(), set()
    for q in bad_odd:
        for p in ev:
            d = (np.array(p) - np.array(q) + n) % s - n
            if np.abs(d).max() <= 2 * w + 1:
                free_e.add(p)
    for p in bad_even | free_e:
        free_e.add(p)
    for p in free_e:
        q = wrap(np.array(p) + COLS[dom(p)])
        free_o.add(q)
    free_o |= bad_odd
    fixed = {p for p in ev if p not in free_e}
    taken = {wrap(np.array(p) + COLS[dom(p)]) for p in fixed}
    free_o -= taken
    fe, fo = sorted(free_e), sorted(free_o)
    fei = {p: i for i, p in enumerate(fe)}
    foi = {p: i for i, p in enumerate(fo)}
    rows, cols = [], []
    for p in fe:
        for d in HEX:
            q = wrap(np.array(p) + d)
            if q in foi:
                rows.append(fei[p])
                cols.append(foi[q])
    g = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(fe), len(fo)))
    m = maximum_bipartite_matching(g, perm_type="column")
    matched = int((m >= 0).sum())
    orient = {}
    for i, j in enumerate(m):
        if j >= 0:
            d = tuple(((np.array(fo[j]) - np.array(fe[i]) + n) % s - n))
            orient[d] = orient.get(d, 0) + 1
    return dict(
        cells=2 * len(ev),
        conflicts=len(bad_odd),
        free_even=len(fe),
        free_odd=len(fo),
        holes=len(fe) - matched + len(fo) - matched,
        wall_pair_orientations=orient,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    args = ap.parse_args()
    for domains in ("AB", "AC", "AD", "ABCD"):
        for axis in (0, 2):
            for w in (0, 1, 2):
                r = build(args.n, w, domains, axis)
                print(
                    f"domains {domains} wall normal {'xyz'[axis]} free width {w}: {r}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
