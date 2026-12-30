import argparse
import time

import numpy as np

from fredkin import counts

RULES = {
    "f at 4": 1 << 4,
    "f at 4,5": (1 << 4) | (1 << 5),
    "f at 5,6": (1 << 5) | (1 << 6),
    "f at 4,6,8": (1 << 4) | (1 << 6) | (1 << 8),
    "f at 4..14": sum(1 << k for k in range(4, 15)),
}


def step(lut, P, C):
    na, nb = counts(C[0], C[1], (0, 1, 2))
    return C, (lut[na] ^ P[0], lut[nb] ^ P[1])


def local_period(series, pmax):
    T = series.shape[0]
    per = np.zeros(series.shape[1], int)
    for p in range(1, pmax + 1):
        same = np.all(series[p:] == series[:-p], axis=0)
        per[(per == 0) & same] = p
    return per


def smooth(field, n, rad):
    f = field.reshape(2, n, n, n)
    out = np.zeros_like(f, dtype=float)
    k = 0
    for dx in range(-rad, rad + 1):
        for dy in range(-rad, rad + 1):
            for dz in range(-rad, rad + 1):
                if dx * dx + dy * dy + dz * dz <= rad * rad:
                    out += np.roll(f, (dx, dy, dz), axis=(1, 2, 3))
                    k += 1
    return (out / k).ravel()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--burn", type=int, default=600)
    ap.add_argument("--rec", type=int, default=256)
    ap.add_argument("--pmax", type=int, default=64)
    args = ap.parse_args()
    n = args.n
    t0 = time.time()
    for name, mask in RULES.items():
        lut = ((mask >> np.arange(15)) & 1).astype(np.uint8)
        for rho in (0.05, 0.15, 0.3, 0.5):
            rng = np.random.default_rng(1)
            P = tuple((rng.random((n, n, n)) < rho).astype(np.uint8) for _ in range(2))
            C = tuple((rng.random((n, n, n)) < rho).astype(np.uint8) for _ in range(2))
            act = []
            for t in range(args.burn):
                P, C = step(lut, P, C)
                if t % 100 == 99:
                    act.append(
                        float(
                            np.mean(
                                np.concatenate(
                                    [(C[0] != P[0]).ravel(), (C[1] != P[1]).ravel()]
                                )
                            )
                        )
                    )
            rec = np.zeros((args.rec, 2 * n**3), np.uint8)
            for t in range(args.rec):
                P, C = step(lut, P, C)
                rec[t] = np.concatenate([C[0].ravel(), C[1].ravel()])
            sw = (rec[1:] != rec[:-1]).mean(0)
            per = local_period(rec, args.pmax)
            dens = smooth(sw, n, 2)
            frozen = sw == 0
            cyc = (per > 1) & ~frozen
            line = (
                f"{name:11s} rho0 {rho:.2f}: activity (switch/cell/tick) burn-in {' '.join(f'{a:.3f}' for a in act[::2])}"
                f" -> {sw.mean():.3f}; cells frozen {frozen.mean():.2f}, short cycles (P<={args.pmax}) "
                f"{cyc.mean():.2f}, aperiodic {(per == 0).mean():.2f}"
            )
            if cyc.sum() > 50:
                q = np.quantile(dens[cyc], [0.2, 0.8])
                lo, hi = cyc & (dens <= q[0]), cyc & (dens >= q[1])
                own_lo = per[lo] * sw[lo]
                own_hi = per[hi] * sw[hi]
                line += (
                    f"; cycle period in ticks: low-activity surroundings {np.median(per[lo]):.0f}, "
                    f"high {np.median(per[hi]):.0f}; periods seen {sorted(set(per[cyc].tolist()))[:10]}"
                )
            print(line + f"  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
