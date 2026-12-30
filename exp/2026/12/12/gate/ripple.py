import argparse
import copy

import numpy as np

from lg import LG, start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--fill", type=float, default=4)
    ap.add_argument("--settle", type=int, default=800)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--move", type=int, default=1)
    a = ap.parse_args()
    g = LG(a.n, 6, swap2=True)
    g.smask = np.arange(14) >= 8
    g.tables()
    start(g, "rest_random", int(a.fill * 2 * a.n**3), np.random.default_rng(5))
    for _ in range(a.settle):
        g.step()
    c = a.n // 2
    h = copy.deepcopy(g)
    sub = h.r[0][c - 4 : c + 4, c - 4 : c + 4, c - 4 : c + 4]
    o = np.unravel_index(np.argmax(sub), sub.shape)
    src = tuple(int(c - 4 + x) for x in o)
    dst = ((src[0] + 1) % a.n, src[1], src[2])
    k = int(min(a.move, h.r[0][src] - h.floor))
    h.r[0][src] -= k
    h.r[0][dst] += k
    print(
        f"ripple: equilibrium fill {a.fill} (n {a.n}), forced switch = {k} stored count(s) moved from {src} (held {g.r[0][src] - g.floor}, neighbour held {g.r[0][dst] - g.floor}) to its +x square "
        f"neighbour; twin run without it. Distance in cells from the switch."
    )
    P = g.pos()
    rr = [np.linalg.norm(P[q] - np.array(src), axis=-1) for q in (0, 1)]
    dirs = {
        "[100]": np.array([1, 0, 0]),
        "[110]": np.array([1, 1, 0]) / np.sqrt(2),
        "[111]": np.array([1, 1, 1]) / np.sqrt(3),
    }
    for s in range(1, a.steps + 1):
        g.step()
        h.step()
        if s % 4 == 0 or s <= 4:
            diff = [(g.r[q] != h.r[q]) | (g.m[q] != h.m[q]).any(0) for q in (0, 1)]
            nd = sum(int(d.sum()) for d in diff)
            r = np.concatenate([rr[q][diff[q]] for q in (0, 1)])
            ext = {}
            for name, u in dirs.items():
                best = 0.0
                for q in (0, 1):
                    x = P[q] - np.array(src)
                    nx = np.linalg.norm(x, axis=-1)
                    al = (x @ u) / np.maximum(nx, 1e-9) > 0.97
                    m = diff[q] & al
                    if m.any():
                        best = max(best, nx[m].max())
                ext[name] = best
            de = sum(
                int(np.abs(g.r[q] - h.r[q]).sum() + (g.m[q] != h.m[q]).sum())
                for q in (0, 1)
            )
            dc = [(h.r[q] + h.m[q].sum(0)) - (g.r[q] + g.m[q].sum(0)) for q in (0, 1)]
            sh = [
                int(sum(dc[q][(rr[q] >= lo) & (rr[q] < lo + 2)].sum() for q in (0, 1)))
                for lo in range(0, 24, 2)
            ]
            print(
                f"  t {s:3d}: sites differing {nd:6d}, max r {r.max() if r.size else 0:5.2f}, mean r {r.mean() if r.size else 0:5.2f}, "
                f"reach [100] {ext['[100]']:.1f} [110] {ext['[110]']:.1f} [111] {ext['[111]']:.1f}, |difference| {de}, "
                f"signed count difference per 2-cell shell {sh}",
                flush=True,
            )


if __name__ == "__main__":
    main()
