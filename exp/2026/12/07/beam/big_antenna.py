import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import csr_matrix

from bloch import HEX, cells

OUT = Path(__file__).resolve().parent.parent / "fig"
BLUE, GRAY, INK = "#257de0", "#9c9c9c", "#1f1f1f"


def build(n):
    idx = np.arange(n**3)
    r = np.stack(np.unravel_index(idx, (n, n, n)), axis=1) * 2
    H = np.array(HEX)

    def site(p):
        q = (p // 2) % n
        return (q[:, 0] * n + q[:, 1]) * n + q[:, 2]

    rows, cols, vals = [], [], []
    k0 = 0
    for a, b, c, d in cells():
        e2 = site(r + H[a] - H[b])
        for s_, sgn in (
            (idx * 8 + a, 1),
            (e2 * 8 + b, -1),
            (e2 * 8 + c, 1),
            (idx * 8 + d, -1),
        ):
            rows.append(k0 + idx)
            cols.append(s_)
            vals.append(np.full(len(idx), sgn, np.int8))
        k0 += len(idx)
    C = csr_matrix(
        (
            np.concatenate(vals).astype(np.float64),
            (np.concatenate(rows), np.concatenate(cols)),
        ),
        shape=(k0, 8 * n**3),
    )
    return C, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--sponge", type=int, default=16)
    ap.add_argument("--dt", type=float, default=0.25)
    ap.add_argument("--periods", type=float, default=14)
    args = ap.parse_args()
    t0 = time.time()
    n = args.n
    C, r = build(n)
    CT = C.T.tocsr()
    c = n // 2
    pos = r.astype(float) / 2 - c
    rb = np.repeat(pos, 8, axis=0) + np.tile(np.array(HEX, float) / 4, (n**3, 1))
    dist_edge = np.min(np.minimum(rb + c, c - rb), axis=1)
    sig_b = 0.5 * np.clip((args.sponge - dist_edge) / args.sponge, 0, 1) ** 2
    pp = np.tile(pos, (24, 1))
    de_p = np.min(np.minimum(pp + c, c - pp), axis=1)
    sig_p = 0.5 * np.clip((args.sponge - de_p) / args.sponge, 0, 1) ** 2
    damp_b = np.exp(-sig_b * args.dt)
    damp_p = np.exp(-sig_p * args.dt)
    src = c * 2
    e0 = (c * n + c) * n + c
    o_dir = 7
    e1 = (c * n + c) * n + c + 1
    hop = np.zeros(C.shape[1])
    hop[e0 * 8 + o_dir] = -1
    hop[e1 * 8 + [i for i, h in enumerate(HEX) if tuple(h) == (1, 1, -1)][0]] = 1
    rr = np.linalg.norm(rb, axis=1)
    cos_t = np.abs(rb[:, 2]) / np.maximum(rr, 1e-9)
    shell = (rr >= 12) & (rr < 28)
    bins = np.linspace(0, 1, 11)
    print(
        f"box {n}^3 even cells ({C.shape[1]} bonds, {C.shape[0]} plaquettes), sponge {args.sponge} cells, "
        f"free radius {c - args.sponge}; dipole = pair hop along z at the centre; {time.time() - t0:.0f}s",
        flush=True,
    )
    res = {}
    for T in (6.0, 8.0, 12.0, 16.0, 24.0):
        w = 2 * np.pi / T
        E = np.zeros(C.shape[1])
        B = np.zeros(C.shape[0])
        tend = args.periods * T
        steps = int(tend / args.dt)
        acc_b = np.zeros(C.shape[1])
        absorbed, cnt, t_avg = 0.0, 0, 0.0
        for s in range(steps):
            t = s * args.dt
            E -= args.dt * w * np.cos(w * t) * hop
            B -= args.dt * (C @ E)
            E += args.dt * (CT @ B)
            if t > tend - 4 * T:
                absorbed += float(
                    ((1 - damp_b**2) * E**2).sum() + ((1 - damp_p**2) * B**2).sum()
                )
                acc_b += E**2
                cnt += 1
                t_avg += args.dt
            E *= damp_b
            B *= damp_p
        acc_b /= cnt
        P = absorbed / t_avg
        ang = np.array(
            [
                acc_b[shell & (cos_t >= lo) & (cos_t < hi)].mean()
                for lo, hi in zip(bins[:-1], bins[1:])
            ]
        )
        res[T] = (
            P,
            ang,
            acc_b.reshape(n**3, 8).sum(1).reshape(n, n, n)[:, c, :].copy(),
        )
        print(
            f"  T {T:4.0f} (lambda {1.2247 * T:5.1f} cells): radiated power into sponge {P:.3e}; shell E^2 by |cos theta| "
            f"0..1: "
            + " ".join(f"{x:.2e}" for x in ang)
            + f"  {time.time() - t0:.0f}s",
            flush=True,
        )
    Ts = np.array(sorted(res))
    Ps = np.array([res[T][0] for T in Ts])
    slope = np.polyfit(np.log(Ts), np.log(Ps), 1)[0]
    print(f"power vs T: T^{slope:.2f} (Larmor at fixed dipole size: T^-4)", flush=True)
    np.savez_compressed(
        OUT.parent / "charge" / "big_antenna.npz",
        Ts=Ts,
        Ps=Ps,
        ang=np.array([res[T][1] for T in Ts]),
        maps=np.array([res[T][2] for T in Ts]),
    )
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    m = res[8.0][2]
    im = ax[0].imshow(
        np.log10(m.T + 1e-14),
        origin="lower",
        cmap="Blues",
        extent=(-c, c, -c, c),
        vmin=np.log10(m.max()) - 5,
        vmax=np.log10(m.max()),
    )
    ax[0].add_patch(
        plt.Rectangle(
            (-c + args.sponge, -c + args.sponge),
            2 * (c - args.sponge),
            2 * (c - args.sponge),
            fill=False,
            ec=GRAY,
            ls="--",
            lw=1,
        )
    )
    ax[0].set(
        xlabel="x (cells)",
        ylabel="z (cells, dipole axis)",
        title="T = 8: time-averaged E^2 (log), x-z plane",
    )
    ax[0].grid(False)
    fig.colorbar(im, ax=ax[0], shrink=0.85, label="log10 E^2 per cell")
    cen = 0.5 * (bins[:-1] + bins[1:])
    for T, col in ((6.0, "#f47230"), (8.0, BLUE), (16.0, "#00b894")):
        a = res[T][1]
        ax[1].plot(cen, a / a.max(), "o-", color=col, label=f"T {T:.0f}")
    ax[1].plot(cen, 1 - cen**2, color=GRAY, ls="--", lw=1, label="sin^2 theta (dipole)")
    ax[1].set(
        xlabel="|cos theta| (0 = equator, 1 = axis)",
        ylabel="shell E^2 (normalised)",
        title="Angular pattern, shell 12-28 cells",
    )
    ax[1].legend(frameon=False)
    ax[2].loglog(
        Ts, Ps, "o-", color=BLUE, ms=8, label=f"absorbed by sponge (fit T^{slope:.2f})"
    )
    ax[2].loglog(
        Ts, Ps[0] * (Ts / Ts[0]) ** -4.0, color=GRAY, ls="--", lw=1, label="Larmor T^-4"
    )
    ax[2].set(
        xlabel="cycle period T", ylabel="radiated power", title="Power vs cycle period"
    )
    ax[2].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "antenna_big.png", dpi=150)
    print(f"saved {OUT / 'antenna_big.png'}; {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
