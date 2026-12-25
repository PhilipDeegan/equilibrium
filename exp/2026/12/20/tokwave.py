import argparse

import numpy as np
from tokens import counts, step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Lx", type=int, default=256)
    ap.add_argument("--Lt", type=int, default=32)
    ap.add_argument("--p", type=float, default=0.3)
    ap.add_argument("--add", type=float, default=1.0)
    ap.add_argument("--w", type=int, default=8)
    ap.add_argument("--x0", type=int, default=40)
    ap.add_argument("--n", type=int, default=180)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--sm", type=int, default=8)
    a = ap.parse_args()
    sh = (a.Lx, a.Lt, a.Lt)
    marks = [60, 120, 180]
    acc = {k: np.zeros(a.Lx) for k in marks}
    single = {}
    extra_tot = 0
    for sd in range(a.seeds):
        rng = np.random.default_rng(100 + sd)
        bits = rng.random(sh + (6,)) < a.p
        bg = np.zeros(sh, dtype=np.uint8)
        for i in range(6):
            bg |= bits[..., i].astype(np.uint8) << i
        S = bg.copy()
        sl = slice(a.x0, a.x0 + a.w)
        put = (rng.random((a.w, a.Lt, a.Lt)) < a.add) & ((S[sl] & 1) == 0)
        S[sl] |= put.astype(np.uint8)
        extra_tot += int(put.sum())
        B = bg
        for k in range(1, a.n + 1):
            S = step(S)
            B = step(B)
            if k in marks:
                d = counts(S).sum(axis=(1, 2)).astype(float) - counts(B).sum(
                    axis=(1, 2)
                )
                acc[k] += d
                if sd == 0:
                    single[k] = d
    ker = np.ones(a.sm) / a.sm
    plane = a.Lt * a.Lt
    print(
        f"tokwave: background fill {a.p}/link ({6 * a.p:.1f}/site), pulse {extra_tot / a.seeds:.0f} extra +x tokens "
        f"({extra_tot / a.seeds / (a.w * plane):.3f}/site in slab), {a.seeds} background arrangements, profile smoothed over "
        f"{a.sm} planes; sound speed of this rule 1/sqrt(3) = 0.577",
        flush=True,
    )
    for k in marks:
        m = np.convolve(acc[k] / a.seeds, ker, mode="same")
        s1 = np.convolve(single[k], ker, mode="same")
        pk = int(np.argmax(m))
        lo, hi = max(pk - 20, 0), min(pk + 20, a.Lx)
        inside = m[lo:hi].sum()
        rest = np.abs(np.delete(m, np.arange(lo, hi))).max()
        rest1 = np.abs(np.delete(s1, np.arange(lo, hi))).max()
        print(
            f"  step {k}: averaged peak at {pk} (speed {(pk - a.x0 - a.w / 2) / k:.3f}), height {m[pk]:.1f} per plane, "
            f"{inside / (extra_tot / a.seeds):.2f} of the extra tokens within +/-20 planes; largest scatter elsewhere "
            f"{rest:.1f} (one arrangement alone: peak {s1[pk]:.1f}, scatter {rest1:.1f})",
            flush=True,
        )
        print(
            "    averaged every 8th plane: " + " ".join(f"{v:.0f}" for v in m[::8]),
            flush=True,
        )


if __name__ == "__main__":
    main()
