import argparse
import time

import numpy as np
from costly import step_cost, step_tcost, step_xcost
from tokens import counts
from tokens import step as step_rev
from tokorder import background


def piston(S, sel, forward):
    tgt, order = (0, (1, 3, 2, 5, 4)) if forward else (1, (0, 2, 3, 4, 5))
    free = sel & (((S >> tgt) & 1) == 0)
    moved = np.zeros(S.shape, dtype=bool)
    for b in order:
        m = free & ~moved & (((S >> b) & 1) == 1)
        S[m] = (S[m] & np.uint8(~(1 << b) & 0xFF)) | np.uint8(1 << tgt)
        moved |= m
    return int(moved.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Lx", type=int, default=1024)
    ap.add_argument("--Lt", type=int, default=32)
    ap.add_argument("--bg", default="random")
    ap.add_argument("--p", type=float, default=0.3)
    ap.add_argument("--shape", default="slab")
    ap.add_argument("--r", type=float, default=10.0)
    ap.add_argument("--w", type=int, default=4)
    ap.add_argument("--x0", type=int, default=20)
    ap.add_argument("--period", type=int, default=24)
    ap.add_argument("--pulses", type=int, default=24)
    ap.add_argument("--planes", default="60,180,360")
    ap.add_argument("--emit", default="pump")
    ap.add_argument("--rule", default="rev")
    ap.add_argument("--settle", type=int, default=0)
    a = ap.parse_args()
    sh = (a.Lx, a.Lt, a.Lt)
    bg = background(a.bg, sh, a.p, 100)
    step = {"cost": step_cost, "xcost": step_xcost, "tcost": step_tcost}.get(
        a.rule, step_rev
    )
    for _ in range(a.settle):
        bg = step(bg)
    X, Y, Z = np.meshgrid(
        np.arange(a.Lx), np.arange(a.Lt), np.arange(a.Lt), indexing="ij"
    )
    c = (a.Lt - 1) / 2
    inside = (X >= a.x0) & (X < a.x0 + a.w)
    if a.shape == "disc":
        inside &= (Y - c) ** 2 + (Z - c) ** 2 <= a.r**2
    planes = [int(s) for s in a.planes.split(",")]
    n = a.period * a.pulses + 800
    S = bg.copy()
    B = bg.copy()
    ser = {p: [] for p in planes}
    added = []
    t0 = time.time()
    for k in range(n):
        if a.emit == "pump" and k % a.period == 0 and k // a.period < a.pulses:
            sel = inside & ((S & 1) == 0)
            S[sel] |= 1
            added.append(int(sel.sum()))
        if a.emit == "piston" and k % (a.period // 2) == 0 and k // a.period < a.pulses:
            added.append(piston(S, inside, (k // (a.period // 2)) % 2 == 0))
        S = step(S)
        B = step(B)
        cs = counts(S)
        cb = counts(B)
        for p in planes:
            ser[p].append(int(cs[p - 2 : p + 2].sum()) - int(cb[p - 2 : p + 2].sum()))
    print(
        f"tokstream [rule {a.rule}, background settled {a.settle} steps] ({a.emit}: {'tokens turned forward/back, count kept' if a.emit == 'piston' else 'extra tokens added'}): background '{a.bg}' ({counts(bg).mean():.2f}/site), {a.pulses} pulses every {a.period} steps, shape {a.shape}"
        f"{f' radius {a.r}' if a.shape == 'disc' else ''}, mean {np.mean(added):.0f} tokens moved/added each (first {added[0]}, "
        f"last {added[-1]}); excess tokens in 4-plane windows at x {planes}; {time.time() - t0:.0f} s",
        flush=True,
    )
    np.savez(
        f"runs/tok/stream_{a.rule}{a.settle}_{a.emit}_{a.bg}_{a.shape}.npz",
        **{f"x{p}": np.array(ser[p]) for p in planes},
        period=a.period,
        pulses=a.pulses,
    )
    for p in planes:
        s = np.array(ser[p], dtype=float)
        lag = int(round((p - a.x0) / 0.55))
        T = a.period
        q = a.pulses // 4
        for half, (j0, j1) in (
            (f"quarter {i + 1}", (i * q, (i + 1) * q)) for i in range(4)
        ):
            seg = s[j0 * T + lag : j1 * T + lag]
            if len(seg) < (j1 - j0) * T:
                print(f"  x {p} {half}: not reached", flush=True)
                continue
            seg = seg - seg.mean()
            F = np.abs(np.fft.rfft(seg)) / len(seg) * 2
            kf = j1 - j0
            line = F[kf] + F[2 * kf] if 2 * kf < len(F) else F[kf]
            mask = np.ones(len(F), bool)
            mask[[0, kf, 2 * kf, 3 * kf]] = False
            floor = np.median(F[mask])
            prof = seg.reshape(kf, T).mean(axis=0)
            print(
                f"  x {p} {half} of the train: amplitude at the pulse rate {F[kf]:.0f} (+2nd harmonic {F[2 * kf]:.0f}), "
                f"median other-rate level {floor:.0f}, ratio {F[kf] / floor:.1f}; period-folded swing {prof.max() - prof.min():.0f}",
                flush=True,
            )
    for p in []:
        vis = []
        for j in range(a.pulses):
            seg = s[j * a.period : (j + 1) * a.period + 300]
            vis.append(0)
        lag = int(round((p - a.x0) / 0.55))
        amps = []
        for j in range(a.pulses + 6):
            lo = j * a.period + lag - a.period // 2
            seg = s[max(lo, 0) : lo + a.period]
            amps.append(seg.max() - seg.min() if len(seg) else np.nan)
        mean_ex = [
            (
                s[j * a.period + lag : j * a.period + lag + a.period].mean()
                if j * a.period + lag + a.period <= len(s)
                else np.nan
            )
            for j in range(a.pulses + 6)
        ]
        print(
            f"  x {p}: per-pulse swing at the window (max - min within each period, arrival-aligned): "
            + " ".join(f"{v:.0f}" for v in amps),
            flush=True,
        )
        print(
            "         mean excess per period: " + " ".join(f"{v:.0f}" for v in mean_ex),
            flush=True,
        )


if __name__ == "__main__":
    main()
