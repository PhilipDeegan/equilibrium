import argparse
import math

import numpy as np

from rotor import ORDERS, Lattice


def run(lat, n):
    occ = bytearray(lat.L**3)
    rot = bytearray(lat.L**3)
    odo = np.zeros(lat.L**3, dtype=np.int64)
    fired = [0] * (lat.L**3)
    delta = lat.delta
    for _ in range(n):
        x = lat.origin
        while occ[x]:
            r = rot[x]
            rot[x] = r + 1 if r < 13 else 0
            fired[x] += 1
            x += delta[r]
        occ[x] = 1
    odo[:] = fired
    return np.frombuffer(bytes(occ), dtype=np.uint8).astype(np.int64), odo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300000)
    ap.add_argument("--order", default="opposites")
    args = ap.parse_args()
    n = args.n
    R = (3 * 4 * n / (4 * math.pi)) ** (1 / 3)
    lat = Lattice(int(1.3 * R) + 4, ORDERS[args.order])
    occ, u = run(lat, n)

    recv = sum(np.roll(u, d) for d in lat.delta)
    src = np.zeros_like(u)
    src[lat.origin] = n
    lap = recv / 14 - u - (occ - src)
    print(f"n={n} R={R:.2f} order={args.order}", flush=True)
    print(
        f"discrete Laplacian residual: max |sum_nb u/14 - u - (occ - n delta)| = {np.abs(lap).max():.3f} "
        f"(bound 13: each of 14 neighbours sends floor/ceil of u/14)",
        flush=True,
    )

    idx = np.flatnonzero(u)
    r = np.linalg.norm(lat.coords(idx), axis=1)
    pred = 1.75 * (n / (math.pi * np.maximum(r, 1e-9)) + r**2 / 6 - R**2 / 2)
    coul = 1.75 * n / (math.pi * np.maximum(r, 1e-9))
    edges = [0.5, 2, 3, 4, 6, 8, 12, 16, 24, 32, 40, 48, 56, 62]
    print(
        f"{'r bin':>10} {'cells':>7} {'u mean':>12} {'pred':>12} {'u/pred':>8} {'(u-quad)/coul':>14}",
        flush=True,
    )
    for a, b in zip(edges[:-1], edges[1:]):
        m = (r >= a) & (r < b)
        if not m.any():
            continue
        um, pm = u[idx][m].mean(), pred[m].mean()
        quad = 1.75 * (r[m] ** 2 / 6 - R**2 / 2)
        cr = ((u[idx][m] - quad) / coul[m]).mean()
        print(
            f"{a:4.1f}-{b:4.1f} {m.sum():7d} {um:12.1f} {pm:12.1f} {um / pm:8.4f} {cr:14.4f}",
            flush=True,
        )
    print(
        f"u at origin {u[lat.origin]}  continuum n/(pi r) has no finite value there",
        flush=True,
    )


if __name__ == "__main__":
    main()
