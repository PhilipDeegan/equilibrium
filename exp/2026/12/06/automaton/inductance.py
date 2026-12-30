import argparse

import numpy as np

from maze import build, kirchhoff


def batches(nbr, s, t, ptr, nb, size):
    out = []
    for _ in range(nb):
        flow = {}
        steps = 0
        for _ in range(size):
            x = s
            while x != t:
                y = nbr[x][ptr[x]]
                ptr[x] = ptr[x] + 1 if ptr[x] + 1 < len(nbr[x]) else 0
                flow[(x, y)] = flow.get((x, y), 0) + 1
                x = y
                steps += 1
        out.append((flow, steps))
    return out


def err(flow, edges, I, size):
    f = np.array([(flow.get((i, j), 0) - flow.get((j, i), 0)) / size for i, j in edges])
    return np.linalg.norm(f - I) / np.linalg.norm(I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", type=float, default=0.3)
    ap.add_argument("--warm", type=int, default=2000)
    ap.add_argument("--size", type=int, default=20)
    ap.add_argument("--nb", type=int, default=12)
    args = ap.parse_args()
    cells, nbr, s, t1 = build(8, args.block, 0)
    pos = {c: i for i, c in enumerate(cells)}
    t2 = max(range(len(cells)), key=lambda i: (cells[i][0] - cells[i][1] - cells[i][2]))
    n = len(nbr)
    edges = [(i, j) for i in range(n) for j in nbr[i] if i < j]
    v2 = kirchhoff(nbr, s, t2)
    I2 = np.array([v2[i] - v2[j] for i, j in edges])
    print(
        f"maze {n} cells; exit moved from {cells[t1]} to {cells[t2]}; batches of {args.size} tokens",
        flush=True,
    )

    ptr = [0] * n
    batches(nbr, s, t1, ptr, args.warm // args.size, args.size)
    switched = batches(nbr, s, t2, ptr, args.nb, args.size)
    fresh = batches(nbr, s, t2, [0] * n, args.nb, args.size)
    rng = np.random.default_rng(0)
    rand = batches(
        nbr, s, t2, [int(rng.integers(len(x))) for x in nbr], args.nb, args.size
    )
    print(
        f"{'tokens k':>8} {'switched':>9} {'fresh':>9} {'scrambled':>10}   (relative L2 error of cumulative net flow / k)",
        flush=True,
    )
    acc = [dict(), dict(), dict()]
    for b in range(args.nb):
        row = []
        for a, runs in zip(acc, (switched, fresh, rand)):
            for key, val in runs[b][0].items():
                a[key] = a.get(key, 0) + val
            row.append(err(a, edges, I2, (b + 1) * args.size))
        k = (b + 1) * args.size
        if (b + 1) & b == 0 or b == args.nb - 1:
            print(
                f"{k:8d} {row[0]:9.4f} {row[1]:9.4f} {row[2]:10.4f}   k*err: {row[0] * k:7.1f} {row[1] * k:7.1f} "
                f"{row[2] * k:7.1f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
