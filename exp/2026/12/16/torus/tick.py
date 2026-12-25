import argparse
import time

import numpy as np


def smoothf(Nu, Nv, w):
    ku = np.fft.fftfreq(Nu)[:, None]
    kv = np.fft.fftfreq(Nv)[None, :]
    return np.exp(-0.5 * (2 * np.pi * w) ** 2 * (ku**2 + kv**2))


def half(L, R, th, ax):
    Lh, Rh = np.roll(L, 1, ax), np.roll(R, -1, ax)
    c, s = np.cos(th), np.sin(th)
    return c * Lh + 1j * s * Rh, 1j * s * Lh + c * Rh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Nv", type=int, default=32)
    ap.add_argument("--aspect", type=float, default=2.0)
    ap.add_argument("--amp", type=float, default=0.5)
    ap.add_argument("--width", type=float, default=0.03)
    ap.add_argument("--geom", type=int, default=1)
    ap.add_argument("--pq", default="1,1;2,1;1,2;3,1;2,3;3,2;4,1;1,3;4,3;5,2")
    ap.add_argument("--cross", type=float, default=100.0)
    ap.add_argument("--tau", type=float, default=2.0)
    ap.add_argument("--noise", type=float, default=0.1)
    ap.add_argument("--seeds", default="1,2,3")
    a = ap.parse_args()
    t0 = time.time()
    Nv = a.Nv
    Nu = int(round(a.aspect * Nv))
    M = Nu * Nv
    v = 2 * np.pi * np.arange(Nv) / Nv
    zg = (
        np.log((a.aspect + np.cos(v)) / a.aspect)[None, :] * np.ones((Nu, 1))
    ) * a.geom
    S = smoothf(Nu, Nv, a.width * Nv)
    uu, vv = np.meshgrid(np.arange(Nu), np.arange(Nv), indexing="ij")
    steps = int(a.cross * Nv)
    tau = a.tau * Nv
    print(
        f"tick torus {Nu}x{Nv}: amp {a.amp}, response width {a.width} of poloidal circumference, turning average over {tau:.0f} ticks "
        f"({a.tau} poloidal crossings), {steps} ticks ({a.cross} crossings), noise {a.noise}, geometry {a.geom}",
        flush=True,
    )
    for pq in a.pq.split(";"):
        p, q = map(int, pq.split(","))
        res = []
        for sd in map(int, a.seeds.split(",")):
            rng = np.random.default_rng(sd)
            ph = 2 * np.pi * (p * uu / Nu + q * vv / Nv)
            nz = (
                lambda: a.noise
                * (rng.standard_normal((Nu, Nv)) + 1j * rng.standard_normal((Nu, Nv)))
                / np.sqrt(2)
            )
            L = np.exp(1j * ph) + nz()
            R = np.exp(-1j * ph) + nz()
            n0 = np.sqrt((abs(L) ** 2 + abs(R) ** 2).sum())
            L, R = L / n0, R / n0
            T = np.real(np.conj(L) * R) * M
            for t in range(steps):
                T += (np.real(np.conj(L) * R) * M - T) / tau
                zs = -a.amp * np.real(np.fft.ifft2(np.fft.fft2(T) * S))
                z = zg + zs
                tu = np.abs(np.roll(z, -1, 0) - np.roll(z, 1, 0)) / 4
                tv = np.abs(np.roll(z, -1, 1) - np.roll(z, 1, 1)) / 4
                L, R = half(L, R, tu, 0)
                L, R = half(L, R, tv, 1)
            F = np.abs(np.fft.fft2(L)) ** 2
            F /= F.sum()
            keep = F[p % Nu, q % Nv]
            o = np.argsort(F.ravel())[::-1][:2]
            top = [
                (
                    (i // Nv + Nu // 2) % Nu - Nu // 2,
                    (i % Nv + Nv // 2) % Nv - Nv // 2,
                    F.ravel()[i],
                )
                for i in o
            ]
            res.append(keep)
            print(
                f"  (p,q) ({p},{q}) seed {sd}: seed mode keeps {keep:.3f} of L | top modes {top[0][0]},{top[0][1]}:{top[0][2]:.3f} "
                f"{top[1][0]},{top[1][1]}:{top[1][2]:.3f} | layers x{np.exp(zs.min() - zs.max()):.3f}-1 | norm "
                f"{(abs(L) ** 2 + abs(R) ** 2).sum():.6f} | {time.time() - t0:.0f}s",
                flush=True,
            )
        print(
            f"  (p,q) ({p},{q}): keeps {np.mean(res):.3f} +- {np.std(res):.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
