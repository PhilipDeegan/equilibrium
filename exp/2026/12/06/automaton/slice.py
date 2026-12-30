import argparse
import time

import numpy as np

SQ = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
HEX_A = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
HEX_B = [(-a, -b, -c) for a, b, c in HEX_A]
WH, WS = 2 / 3, 1 / 3


def lap(A, B):
    la = -14 * 0 * A
    la = -(8 * WH + 6 * WS) * A
    lb = -(8 * WH + 6 * WS) * B
    for s in SQ:
        la = la + WS * np.roll(A, s, axis=(0, 1, 2))
        lb = lb + WS * np.roll(B, s, axis=(0, 1, 2))
    for s in HEX_A:
        la = la + WH * np.roll(B, s, axis=(0, 1, 2))
    for s in HEX_B:
        lb = lb + WH * np.roll(A, s, axis=(0, 1, 2))
    return la, lb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int, default=256)
    ap.add_argument("--ny", type=int, default=2)
    ap.add_argument("--nz", type=int, default=512)
    ap.add_argument("--eps", type=float, default=0.02)
    ap.add_argument("--dist", type=float, default=300)
    ap.add_argument("--dt", type=float, default=0.3)
    ap.add_argument("--wx", type=float, default=24)
    ap.add_argument("--wz", type=float, default=48)
    args = ap.parse_args()
    nx, ny, nz = args.nx, args.ny, args.nz
    ia = np.indices((nx, ny, nz)).astype(float)
    xa, za = ia[0], ia[2]
    xb, zb = ia[0] + 0.5, ia[2] + 0.5
    xa, xb = (xa + nx / 2) % nx - nx / 2, (xb + nx / 2) % nx - nx / 2
    za, zb = za - nz / 4, zb - nz / 4

    def speed(x):
        return 1 - args.eps * np.sin(2 * np.pi * x / nx)

    ca2, cb2 = speed(xa) ** 2, speed(xb) ** 2
    g = args.eps * 2 * np.pi / nx
    print(
        f"slab {nx} x {ny} x {nz} cells, periodic, hex:square weights 2:1; speed 1 - {args.eps} sin(2 pi x / {nx}): "
        f"denser side x > 0; ray prediction at x=0: drift toward +x = g z^2 / 2, g = {g:.2e}",
        flush=True,
    )
    steps = int(args.dist / args.dt)

    def ray(zend):
        x, v, h = 0.0, 0.0, 0.01
        for _ in range(int(zend / h)):
            cx = speed(x)
            dc = -args.eps * 2 * np.pi / nx * np.cos(2 * np.pi * x / nx)
            v += -(1 + v * v) * dc / cx * h
            x += v * h
        return x

    for N in (4, 6, 8, 16, 32):
        k = 2 * np.pi / N
        t0 = time.time()

        def packet(x, z, shift):
            zz = z - shift
            return np.exp(-((x / args.wx) ** 2) - (zz / args.wz) ** 2) * np.cos(k * zz)

        PA, PB = packet(xa, za, -args.dt), packet(xb, zb, -args.dt)
        CA, CB = packet(xa, za, 0.0), packet(xb, zb, 0.0)
        rows = []
        for s in range(1, steps + 1):
            la, lb = lap(CA, CB)
            NA = 2 * CA - PA + args.dt**2 * ca2 * la
            NB = 2 * CB - PB + args.dt**2 * cb2 * lb
            PA, PB, CA, CB = CA, CB, NA, NB
            if s % (steps // 4) == 0:
                e = np.concatenate([CA.ravel() ** 2, CB.ravel() ** 2])
                x = np.concatenate([xa.ravel(), xb.ravel()])
                z = np.concatenate([za.ravel(), zb.ravel()])
                xc = (e @ x) / e.sum()
                zc = (e @ z) / e.sum()
                dz = s * args.dt
                rows.append((zc, xc, ray(zc), zc / dz))
        line = " ".join(
            f"travelled {d:.0f}: drift {x:.2f} (ray {p:.2f})" for d, x, p, _ in rows
        )
        print(
            f"lambda {N:2d} cells: {line}; group speed {rows[-1][3]:.4f}; ratio drift/ray at end "
            f"{rows[-1][1] / rows[-1][2]:.4f}  {time.time() - t0:.0f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
