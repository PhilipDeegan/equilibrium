import argparse
import itertools
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

HEX = [np.array(h) for h in itertools.product((-1, 1), repeat=3)]
COL = np.array((1, 1, 1))


class Gap:
    def __init__(self, nxy, nz, g, seed):
        self.nxy, self.nz = nxy, nz
        ev = np.array(
            [
                (x, y, z)
                for x in range(0, 2 * nxy, 2)
                for y in range(0, 2 * nxy, 2)
                for z in range(0, 2 * nz, 2)
            ]
        )
        self.ev = ev
        self.m = len(ev)
        z0 = nz // 2 - g // 2
        self.gap = (z0, z0 + g)
        self.in_gap = lambda p: (p[..., 2] // 2 >= z0) & (p[..., 2] // 2 < z0 + g)
        rng = np.random.default_rng(seed)
        rows, cols, w = [], [], []
        for h in HEX:
            q = ev + h
            ok = (q[:, 2] >= 1) & (q[:, 2] < 2 * nz)
            idx = np.flatnonzero(ok)
            j = self.oidx(q[idx])
            gapish = self.in_gap(ev[idx]) | self.in_gap(q[idx] - 1)
            col = (h == COL).all()
            wt = np.where(gapish, 1.0 if col else 1000.0, 1.0 + rng.random(len(idx)))
            rows.append(idx)
            cols.append(j)
            w.append(wt)
        self.rows, self.cols = np.concatenate(rows), np.concatenate(cols)
        g0 = csr_matrix(
            (np.concatenate(w), (self.rows, self.cols)), shape=(self.m, self.m)
        )
        r, c = min_weight_full_bipartite_matching(g0)
        self.bg = np.empty(self.m, dtype=int)
        self.bg[r] = c
        gp = np.flatnonzero(self.in_gap(ev))
        assert (self.bg[gp] == self.oidx(ev[gp] + COL)).all()

    def oidx(self, q):
        q = q - 1
        return (
            (q[..., 0] % (2 * self.nxy)) // 2 * self.nxy
            + (q[..., 1] % (2 * self.nxy)) // 2
        ) * self.nz + q[..., 2] // 2

    def opos(self, j):
        a, b, c = np.unravel_index(j, (self.nxy, self.nxy, self.nz))
        return np.stack([a, b, c], axis=-1) * 2 + 1

    def solve(self, rem_e, rem_o, P):
        m = self.m
        keep_e = np.setdiff1d(np.arange(m), rem_e)
        keep_o = np.setdiff1d(np.arange(m), rem_o)
        ei = -np.ones(m, dtype=int)
        ei[keep_e] = np.arange(len(keep_e))
        oi = -np.ones(m, dtype=int)
        oi[keep_o] = np.arange(len(keep_o))
        r, c = ei[self.rows], oi[self.cols]
        ok = (r >= 0) & (c >= 0)
        r, c = r[ok], c[ok]
        w = np.where(self.bg[self.rows[ok]] == self.cols[ok], 1.0, 2.0)
        ne, no = len(keep_e), len(keep_o)
        R = np.concatenate([r, np.arange(ne), ne + np.arange(no)])
        C = np.concatenate([c, no + np.arange(ne), np.arange(no)])
        W = np.concatenate([w, np.full(ne, P), np.full(no, P)])
        DR, DC = ne + np.arange(no), no + np.arange(ne)
        RR, CC = np.meshgrid(DR, DC, indexing="ij")
        R = np.concatenate([R, RR.ravel()])
        C = np.concatenate([C, CC.ravel()])
        W = np.concatenate([W, np.full(RR.size, 1e-6)])
        G = csr_matrix((W, (R, C)), shape=(ne + no, no + ne))
        rr, cc = min_weight_full_bipartite_matching(G)
        real = (rr < ne) & (cc < no)
        partner = -np.ones(m, dtype=int)
        partner[keep_e[rr[real]]] = keep_o[cc[real]]
        holes = int(((rr < ne) & (cc >= no)).sum() + ((rr >= ne) & (cc < no)).sum())
        changed = np.flatnonzero((partner != self.bg) & (partner >= 0))
        gap_changed = int(self.in_gap(self.ev[changed]).sum())
        return holes, gap_changed, len(changed)


def charges(gp, k, polarity, rng_seed=1):
    ev = gp.ev
    zA = (gp.gap[0] - 2) * 2
    zB = (gp.gap[1] + 1) * 2
    rng = np.random.default_rng(rng_seed)
    a = np.flatnonzero(ev[:, 2] == zA)
    b = np.flatnonzero(ev[:, 2] == zB)
    a = rng.choice(a, k, replace=False)
    b = rng.choice(b, k, replace=False)
    if polarity == "even holes low":
        return b, gp.bg[a]
    return a, gp.bg[b]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nxy", type=int, default=6)
    ap.add_argument("--nz", type=int, default=14)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--gaps", default="1,2,3,4")
    ap.add_argument("--P", default="1,2,4,8,16,32,64")
    args = ap.parse_args()
    for g in map(int, args.gaps.split(",")):
        t0 = time.time()
        gp = Gap(args.nxy, args.nz, g, seed=0)
        for pol in ("even holes low", "odd holes low"):
            out = []
            for P in map(float, args.P.split(",")):
                rem_e, rem_o = charges(gp, args.k, pol)
                holes, gch, ch = gp.solve(rem_e, rem_o, P)
                out.append(f"P{P:g}:{holes}/{gch}")
            print(
                f"gap {g} cells, k {args.k}, {pol}, holes/gap-pairs changed: "
                + " ".join(out)
                + f"  {time.time() - t0:.0f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
