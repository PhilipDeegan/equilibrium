import argparse
import collections
import math
import time

import numpy as np

HEX = [(a, b, c) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
SQ = [(2, 0, 0), (-2, 0, 0), (0, 2, 0), (0, -2, 0), (0, 0, 2), (0, 0, -2)]
ORDERS = {
    "listed": HEX + SQ,
    "interleaved": [v for pair in zip(HEX, SQ) for v in pair] + HEX[6:],
    "opposites": [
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
    ],
}


class Lattice:
    def __init__(self, half, order):
        self.L = 2 * half + 1
        self.c = half
        self.dirs = np.array(order)
        assert len({tuple(v) for v in order}) == 14
        L = self.L
        self.delta = [int((dx * L + dy) * L + dz) for dx, dy, dz in order]
        self.origin = (half * L + half) * L + half

    def coords(self, idx):
        idx = np.asarray(idx)
        L = self.L
        return np.stack([idx // (L * L), (idx // L) % L, idx % L], axis=-1) - self.c


def aggregate(lat, n, mode):
    occ = bytearray(lat.L**3)
    rot = bytearray(lat.L**3)
    delta = lat.delta
    steps = 0

    def route(x):
        r = rot[x]
        rot[x] = r + 1 if r < 13 else 0
        return x + delta[r]

    if mode == "seq":
        for _ in range(n):
            x = lat.origin
            while occ[x]:
                x = route(x)
                steps += 1
            occ[x] = 1
    else:
        q = collections.deque([lat.origin] * n)
        pop = q.popleft if mode == "fifo" else q.pop
        while q:
            x = pop()
            if occ[x]:
                q.append(route(x))
                steps += 1
            else:
                occ[x] = 1
    return occ, rot, steps


def hop_ball(lat, n):
    occ = bytearray(lat.L**3)
    occ[lat.origin] = 1
    front, count = [lat.origin], 1
    while count < n:
        nxt = []
        for x in front:
            for d in lat.delta:
                y = x + d
                if not occ[y]:
                    occ[y] = 1
                    nxt.append(y)
        front = nxt
        count += len(nxt)
    return occ


def shape(lat, occ):
    o = np.frombuffer(bytes(occ), dtype=np.uint8).astype(bool)
    inside = np.flatnonzero(o)
    n = len(inside)
    r_out = np.linalg.norm(lat.coords(inside), axis=1).max()
    nb = np.unique(np.concatenate([inside + d for d in lat.delta]))
    hole = nb[~o[nb]]
    r_in = np.linalg.norm(lat.coords(hole), axis=1).min()
    r_ball = (3 * 4 * n / (4 * math.pi)) ** (1 / 3)
    return n, r_in, r_out, r_ball


def report(tag, lat, occ):
    n, r_in, r_out, r_ball = shape(lat, occ)
    print(
        f"  {tag:28s} n={n:7d} r_ball={r_ball:6.2f} r_in={r_in:6.2f} r_out={r_out:6.2f} "
        f"(r_out-r_in)/r_ball={(r_out - r_in) / r_ball:.3f}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--orders", default="listed,interleaved,opposites")
    ap.add_argument("--check-order", action="store_true")
    args = ap.parse_args()
    half = int(1.3 * (3 * 4 * args.n / (4 * math.pi)) ** (1 / 3)) + 4

    for name in args.orders.split(","):
        lat = Lattice(half, ORDERS[name])
        t0 = time.time()
        occ, rot, steps = aggregate(lat, args.n, "seq")
        print(
            f"rotor order '{name}': {steps} routings, {time.time() - t0:.1f}s",
            flush=True,
        )
        report("rotor aggregation", lat, occ)
        if args.check_order:
            for mode in ("fifo", "lifo"):
                occ2, rot2, _ = aggregate(lat, args.n, mode)
                print(
                    f"  order independence seq vs {mode}: cluster {occ == occ2}, rotors {rot == rot2}",
                    flush=True,
                )

    lat = Lattice(half, ORDERS["listed"])
    report("hop ball (reference)", lat, hop_ball(lat, args.n))


if __name__ == "__main__":
    main()
