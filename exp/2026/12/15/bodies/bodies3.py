import argparse
import sys
import time
from pathlib import Path

import numba as nb
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "14/clock"))
from clock import sheet


@nb.njit(cache=True)
def hold(n, cap, i):
    return cap / (cap - n + i)


@nb.njit(cache=True)
def take(n, cap, i):
    if n + i > cap:
        return 1e300
    return cap / (cap - n - i + 1)


@nb.njit(cache=True)
def run(
    nbr,
    far_ptr,
    far_idx,
    body,
    cap,
    n0,
    ticks,
    drive,
    drive_at,
    sink_at,
    S,
    frozen,
    rec_from,
    order,
    Ea,
    det,
    win,
):
    K = nbr.shape[0]
    n = n0.copy()
    nf = n0.copy()
    sizes = np.zeros(S + 1, np.int64)
    hl = np.zeros(cap + 1, np.int64)
    last_target = -np.ones(K, np.int64)
    repeats = 0
    farmoves = 0
    nwin = ticks // win + 1
    wcount = np.zeros(nwin, np.int64)
    wsize = np.zeros(nwin, np.int64)
    dsz = np.zeros(S + 1, np.int64)
    for t in range(ticks):
        for c in drive_at:
            for _ in range(drive):
                if n[c] < cap:
                    n[c] += 1
        for c in sink_at:
            n[c] = 0
        for k in order:
            if n[k] == 0:
                continue
            best_g, best_j, best_s = 0.0, -1, 0
            for m in range(12):
                j = nbr[k, m]
                if j < 0:
                    continue
                nj = nf[j] if frozen else n[j]
                g = hold(n[k], cap, 1) - take(nj, cap, 1)
                if g > best_g:
                    best_g, best_j, best_s = g, j, 1
            for ii in range(far_ptr[k], far_ptr[k + 1]):
                j = far_idx[ii]
                nj = nf[j] if frozen else n[j]
                acc = 0.0
                for s in range(1, min(n[k], S) + 1):
                    acc += hold(n[k], cap, s) - take(nj, cap, s)
                    if acc > Ea[body[k]] and acc - Ea[body[k]] > best_g:
                        best_g, best_j, best_s = acc - Ea[body[k]], j, s
            if best_j >= 0 and n[best_j] + best_s <= cap:
                n[k] -= best_s
                n[best_j] += best_s
                if body[best_j] != body[k]:
                    wcount[t // win] += 1
                    wsize[t // win] += best_s
                    if body[best_j] == det and t >= rec_from:
                        dsz[best_s] += 1
                    if t >= rec_from:
                        sizes[best_s] += 1
                        farmoves += 1
                        if last_target[k] == best_j:
                            repeats += 1
                    last_target[k] = best_j
        if t >= rec_from:
            for k in range(K):
                hl[n[k]] += 1
    return n, sizes, hl, repeats, farmoves, wcount, wsize, dsz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--G", type=int, default=4)
    ap.add_argument("--Ea", type=float, default=0.0)
    ap.add_argument("--Easpread", type=float, default=0.0)
    ap.add_argument("--R", type=int, default=6)
    ap.add_argument("--gap", type=float, default=3.0)
    ap.add_argument("--reach", type=float, default=5.0)
    ap.add_argument("--cap", type=int, default=200)
    ap.add_argument("--S", type=int, default=64)
    ap.add_argument("--drive", type=int, default=2)
    ap.add_argument("--closed", type=float, default=0.0)
    ap.add_argument("--initspread", type=float, default=1.0)
    ap.add_argument("--win", type=int, default=1000)
    ap.add_argument("--matseed", type=int, default=0)
    ap.add_argument("--hot", type=int, default=0)
    ap.add_argument("--spot", type=float, default=2.5)
    ap.add_argument("--ticks", type=int, default=20000)
    ap.add_argument("--frozen", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    t0 = time.time()
    P1, nb1 = sheet(a.R)
    m = len(P1)
    width = 2 * a.R + a.gap
    a.B = a.G * a.G
    P = np.concatenate(
        [P1 + [(b % a.G) * width, (b // a.G) * width] for b in range(a.B)]
    )
    body = np.repeat(np.arange(a.B), m)
    nbr = np.concatenate([np.where(nb1 >= 0, nb1 + b * m, -1) for b in range(a.B)])
    tree = cKDTree(P)
    far = [
        [j for j in tree.query_ball_point(P[k], a.reach) if body[j] != body[k]]
        for k in range(len(P))
    ]
    far_ptr = np.zeros(len(P) + 1, np.int64)
    far_ptr[1:] = np.cumsum([len(f) for f in far])
    far_idx = np.array([j for f in far for j in f], np.int64)
    rng = np.random.default_rng(a.seed)
    n0 = rng.integers(0, 10, len(P)).astype(np.int64)
    order = rng.permutation(len(P)).astype(np.int64)
    r1 = np.hypot(*(P1.T))
    spot = np.where(r1 < a.spot)[0]
    drive_at = np.concatenate([b * m + spot for b in range(a.G)])
    sink_at = np.concatenate([b * m + spot for b in range(a.B - a.G, a.B)])
    mrng = np.random.default_rng(1000 + a.matseed)
    Ea = (
        a.Ea * np.exp(a.Easpread * mrng.standard_normal(a.B))
        if a.Easpread
        else np.full(a.B, a.Ea)
    )
    det = (a.G // 2) * a.G + a.G // 2
    if a.closed:
        lev = np.exp(a.initspread * rng.standard_normal(a.B))
        lev = a.closed * lev / lev.mean()
        n0 = np.minimum(
            np.round(lev[body] + rng.integers(0, 3, len(P))), a.cap - 1
        ).astype(np.int64)
        drive_at = np.zeros(0, np.int64)
        sink_at = np.zeros(0, np.int64)
        rec_from = a.ticks // 2
    if a.hot:
        n0 = np.where(body == 0, a.hot, 0).astype(np.int64) + rng.integers(0, 3, len(P))
        drive_at = np.zeros(0, np.int64)
        sink_at = np.zeros(0, np.int64)
        rec_from = 0
    E0 = n0.sum()
    n, sizes, hl, rep, fm, wc, ws, dsz = run(
        nbr,
        far_ptr,
        far_idx,
        body,
        a.cap,
        n0,
        a.ticks,
        a.drive,
        drive_at,
        sink_at,
        a.S,
        a.frozen,
        rec_from,
        order,
        Ea,
        det,
        a.win,
    )
    span = a.ticks - rec_from
    edge = np.array([len(f) > 0 for f in far])
    print(
        f"bodies: {a.B} sheets of {m} sites (12 nbrs), gap {a.gap}, reach {a.reach} ({edge.sum()} sites see another body), cap {a.cap}, "
        f"drive {a.drive}/tick on {len(drive_at)} centre sites of body 0, sink at centre of body {a.B - 1}, "
        f"{'FROZEN willingness' if a.frozen else 'live willingness'}, deterministic rule, seed {a.seed} (start + order) | {time.time() - t0:.0f}s"
    )
    print(
        f"  activation Ea {a.Ea} spread {a.Easpread}; row mean content (top heated -> bottom cooled): "
        + " ".join(f"{n[(body // a.G) == r].mean():.1f}" for r in range(a.G))
    )
    print(
        f"  far transfers per tick {fm / span:.2f}, same target as the site's previous far transfer {rep / max(fm, 1):.3f}"
    )
    ss = np.arange(a.S + 1)
    sp = sizes / max(sizes.sum(), 1)
    print(
        "  far packet sizes 1..24: "
        + " ".join(f"{x:.3f}" for x in sp[1:25])
        + f" | mean {(ss * sizes).sum() / max(sizes.sum(), 1):.2f}"
    )
    nz = [s for s in range(1, a.S) if sizes[s] > 0 and sizes[s + 1] > 0]
    print(
        "  ratios n(s+1)/n(s): "
        + " ".join(f"{sizes[s + 1] / sizes[s]:.2f}" for s in nz[:14])
    )
    print(
        f"  energy {E0} -> {n.sum()} | far transfers per {a.win} ticks: "
        + " ".join(str(x) for x in wc[: a.ticks // a.win])
    )
    print(
        "  detector body (centre) received sizes 1..24 (2nd half): "
        + " ".join(f"{x / max(dsz.sum(), 1):.3f}" for x in dsz[1:25])
        + f" (n {dsz.sum()})"
    )
    print(
        f"  body content spread at end: mean {np.array([n[body == b].mean() for b in range(a.B)]).mean():.1f} sd {np.array([n[body == b].mean() for b in range(a.B)]).std():.1f}"
    )
    v = n[edge]
    print(f"  edge sites (final snapshot): mean {v.mean():.1f} sd {v.std():.1f}")


if __name__ == "__main__":
    main()
