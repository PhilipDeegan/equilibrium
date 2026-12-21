import argparse
import hashlib
import itertools
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "12" / "gate"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "13" / "gate"))
from swap import HEX_E, Swap

HEX_O = [tuple(-x for x in o) for o in HEX_E]
SCHED = 64


def grow(n, k, rng):
    c = n // 2
    cl = {(0, c, c, c)}
    while len(cl) < k:
        lat, x, y, z = list(cl)[rng.integers(len(cl))]
        o = (HEX_O if lat == 0 else HEX_E)[rng.integers(8)]
        cl.add((1 - lat, (x + o[0]) % n, (y + o[1]) % n, (z + o[2]) % n))
    return cl


def setup(n, k, bg, e, seed):
    rng = np.random.default_rng(seed)
    s = [np.zeros((n,) * 3, np.int8) for _ in (0, 1)]
    cl = sorted(grow(n, k, rng))
    for lat, x, y, z in cl:
        s[lat][x, y, z] = 1
    d = [np.full((n,) * 3, float(bg)) for _ in (0, 1)]
    for _ in range(e):
        lat, x, y, z = cl[rng.integers(len(cl))]
        d[lat][x, y, z] += 1
    g = Swap(s, d)
    g.pool = True
    return g


def ref(g):
    for lat in (0, 1):
        w = np.flatnonzero(g.s[lat])
        if w.size:
            return np.array(np.unravel_index(w[0], g.s[lat].shape))
    return np.zeros(3, int)


def key(g, r):
    h = hashlib.blake2b(digest_size=16)
    for a in (g.s[0], g.s[1], g.d[0], g.d[1]):
        h.update(np.roll(a, tuple(-r), (0, 1, 2)).tobytes())
    return h.digest()


def spread(g, n, r):
    pts = []
    for lat in (0, 1):
        w = np.argwhere(g.s[lat] == 1) + 0.5 * lat
        pts.append(((w - r) + n / 2) % n - n / 2)
    p = np.concatenate(pts)
    return float(np.sqrt(((p - p.mean(0)) ** 2).sum(1).mean()))


def run(args):
    n, k, bg, e, seed, tmax = args
    g = setup(n, k, bg, e, seed)
    T0, r0 = g.total(), ref(g)
    rg0 = spread(g, n, r0)
    seen = {}
    swaps = 0
    out = None
    for t in range(tmax + 1):
        if t % SCHED == 0:
            r = ref(g)
            kk = key(g, r)
            if kk in seen:
                t1, r1 = seen[kk]
                sh = tuple(int(v) for v in (((r - r1) + n // 2) % n - n // 2))
                out = (t1, t - t1, sh)
                break
            seen[kk] = (t, r)
        sw, _ = g.step()
        swaps += sw
    r = ref(g)
    rg = spread(g, n, r)
    act = swaps / max(t, 1)
    if out is None:
        kind = "open"
        return (k, bg, e, seed, kind, -1, -1, (0, 0, 0), rg0, rg, act, g.total() == T0)
    t1, P, sh = out
    kind = "still" if act == 0 else ("bounded" if sh == (0, 0, 0) else "moving")
    return (k, bg, e, seed, kind, t1, P, sh, rg0, rg, act, g.total() == T0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--ks", default="2,3,4,6,8,12,16,24")
    ap.add_argument("--bgs", default="0,1,2")
    ap.add_argument("--es", default="0,8")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--tmax", type=int, default=32000)
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    t0 = time.time()
    jobs = [
        (a.n, int(k), int(b), int(e), s, a.tmax)
        for k, b, e, s in itertools.product(
            a.ks.split(","), a.bgs.split(","), a.es.split(","), range(a.seeds)
        )
    ]
    print(
        f"cycles: swap rule (pool), single cluster of k minority sites in an all-0 vacuum, periodic n {a.n}; stores uniform bg + e extra on the cluster; "
        f"state compared every {SCHED} ticks (rule schedule) up to translation; tmax {a.tmax}; {len(jobs)} runs",
        flush=True,
    )
    with Pool(a.procs) as p:
        for k, b, e, s, kind, t1, P, sh, rg0, rg, act, ok in p.imap(run, jobs):
            print(
                f"  k {k:3d} bg {b} e {e:2d} seed {s}: {kind:7s} enters at {t1:6d} period {P:6d} shift {sh} | spread {rg0:5.2f} -> {rg:5.2f} | swaps/tick {act:.3f} | E kept {ok} | {time.time() - t0:.0f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
