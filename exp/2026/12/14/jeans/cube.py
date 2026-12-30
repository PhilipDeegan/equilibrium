import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "12/07/receiver"))
from big_antenna import build
from bloch import HEX, cells


def geometry(n):
    C, r = build(n)
    c = r / 2.0
    H = np.array(HEX, float)
    bpos = np.repeat(c, 8, axis=0) + np.tile(H / 4, (n**3, 1))
    ev = np.repeat(c, 8, axis=0)
    od = ev + np.tile(H / 2, (n**3, 1))
    P = cells()
    off = np.array(
        [
            (np.zeros(3) + H[a] / 2 + (H[a] - H[b]) / 2 + (H[a] - H[b] + H[cc]) / 2) / 4
            for a, b, cc, d in P
        ]
    )
    ppos = np.concatenate([c + o for o in off])
    return C, bpos, ev, od, ppos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=56)
    ap.add_argument("--L", default="20,21,23")
    ap.add_argument("--hole", type=int, default=4)
    ap.add_argument("--smooth", type=int, default=40)
    ap.add_argument("--t", type=float, default=400.0)
    ap.add_argument("--dt", type=float, default=0.25)
    ap.add_argument("--R", type=float, default=14.0)
    ap.add_argument("--sponge", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    n, dt = a.n, a.dt
    L = np.array([int(x) for x in a.L.split(",")], float)
    t0 = time.time()
    C, bpos, ev, od, ppos = geometry(n)
    CT = C.T.tocsr()
    lo = np.array([a.sponge + 2, (n - L[1]) / 2, (n - L[2]) / 2])
    hi = lo + L
    ins = lambda p: np.all((p > lo) & (p < hi), axis=1)
    shell = lambda p: np.all((p > lo - 1) & (p < hi + 1), axis=1) & ~ins(p)
    cav = ins(ev) & ins(od)
    wall = shell(ev) | shell(od)
    yc, zc = (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2
    hole_b = (
        (a.hole > 0)
        & (bpos[:, 0] > hi[0] - 0.5)
        & (np.abs(bpos[:, 1] - yc) <= a.hole / 2)
        & (np.abs(bpos[:, 2] - zc) <= a.hole / 2)
    )
    frozen = wall & ~cav & ~hole_b
    live = ~frozen
    dist = lambda p: np.min(np.minimum(p, n - p), axis=1)
    db = np.exp(-0.5 * np.clip((a.sponge - dist(bpos)) / a.sponge, 0, 1) ** 2 * dt)
    dp = np.exp(-0.5 * np.clip((a.sponge - dist(ppos)) / a.sponge, 0, 1) ** 2 * dt)
    rng = np.random.default_rng(a.seed)
    pin = ins(ppos)
    B0 = np.where(pin, rng.standard_normal(C.shape[0]), 0.0)
    E = CT @ B0
    E[~cav] = 0
    for _ in range(a.smooth):
        E = E - 0.04 * (CT @ (C @ E))
        E[~cav] = 0
    E /= np.sqrt((E * E).sum())
    B = np.zeros(C.shape[0])
    hc = np.array([hi[0] + 0.5, yc, zc])
    rel = bpos - hc
    rr = np.linalg.norm(rel, axis=1)
    ring = (np.abs(rr - a.R) < 1.0) & (rel[:, 0] > 0)
    ang = np.degrees(np.arccos(np.clip(rel[:, 0] / np.maximum(rr, 1e-9), -1, 1)))
    bins = np.arange(0, 91, 10)
    which = np.digitize(ang, bins) - 1
    probe_in = np.where(cav)[0][rng.choice(cav.sum(), 64, replace=False)]
    probe_out = [np.where(ring & (which == k))[0][:16] for k in range(9)]
    nsteps = int(a.t / dt)
    print(
        f"JeansCube: box {n}^3, cavity {L.astype(int).tolist()} cells, conductor walls, hole {a.hole}x{a.hole} on +x, sponge {a.sponge}, "
        f"seed band via {a.smooth} smoothing steps, detector ring radius {a.R}, dt {dt}, t {a.t} | setup {time.time() - t0:.0f}s",
        flush=True,
    )
    ser_in, ser_out, absorbed, cavE = [], [], np.zeros(9), []
    for s in range(nsteps):
        B -= dt * (C @ E)
        E += dt * (CT @ B)
        E[frozen] = 0
        before = E * E
        E *= db
        B *= dp
        lost = before - E * E
        if s % 2 == 0:
            ser_in.append(E[probe_in].copy())
            ser_out.append([E[p].copy() for p in probe_out])
        ring_e = E * E
        for k in range(9):
            absorbed[k] += ring_e[ring & (which == k)].sum() * dt
        if s % int(20 / dt) == 0:
            ce = 0.5 * ((E[cav] ** 2).sum() + (B[pin] ** 2).sum())
            cavE.append(ce)
            print(
                f"  t {s * dt:6.1f}: cavity field energy {ce:.4e} | {time.time() - t0:.0f}s",
                flush=True,
            )
    ser_in = np.array(ser_in)
    T = ser_in.shape[0]
    f = np.fft.rfftfreq(T, d=2 * dt) * 2 * np.pi
    half = T // 2
    spec = lambda x: (
        np.abs(np.fft.rfft(x * np.hanning(len(x))[:, None], axis=0)) ** 2
    ).sum(1)
    s1 = spec(ser_in[:half])
    s2 = spec(ser_in[half:])
    fh = np.fft.rfftfreq(half, d=2 * dt) * 2 * np.pi
    edges = np.arange(0, 5.01, 0.25)
    band = lambda s: np.array(
        [s[(fh >= edges[i]) & (fh < edges[i + 1])].sum() for i in range(len(edges) - 1)]
    )
    b1, b2 = band(s1), band(s2)
    print("  cavity spectrum, first vs second half (normalised), omega bins of 0.25:")
    print(
        "    "
        + " ".join(
            f"{edges[i]:.2f}:{b1[i] / b1.sum():.3f}/{b2[i] / b2.sum():.3f}"
            for i in range(len(b1))
            if b1[i] / b1.sum() > 0.005 or b2[i] / b2.sum() > 0.005
        )
    )
    ce = np.array(cavE)
    rate = -np.polyfit(np.arange(len(ce)) * 20, np.log(np.maximum(ce, 1e-300)), 1)[0]
    print(
        f"  cavity energy decay rate {rate:.3e} per unit time (lifetime {1 / rate if rate > 0 else np.inf:.0f})"
    )
    so = np.array(ser_out, dtype=object)
    allout = np.concatenate(
        [np.array([row[k] for row in ser_out]) for k in range(9)], axis=1
    )
    so_full = (np.abs(np.fft.rfft(allout * np.hanning(T)[:, None], axis=0)) ** 2).sum(1)
    si_full = spec(ser_in)
    fb = np.arange(0.25, 2.51, 0.25)
    tr = [
        so_full[(f >= fb[i]) & (f < fb[i + 1])].sum()
        / max(si_full[(f >= fb[i]) & (f < fb[i + 1])].sum(), 1e-300)
        for i in range(len(fb) - 1)
    ]
    print(
        "  transmission (detector / cavity spectral power) per omega bin: "
        + " ".join(f"{fb[i]:.2f}:{tr[i]:.2e}" for i in range(len(tr)))
    )
    rngs = [(0.25, 0.75), (0.75, 1.25), (1.25, 2.0)]
    print(
        "  detector ring, angle from hole normal: power per ring probe in omega ranges "
        + str(rngs)
    )
    for k in range(9):
        x = np.array([row[k] for row in ser_out])
        sp = (np.abs(np.fft.rfft(x * np.hanning(len(x))[:, None], axis=0)) ** 2).sum(1)
        cnt = (ring & (which == k)).sum()
        pr = [sp[(f >= u) & (f < v)].sum() / max(x.shape[1], 1) for u, v in rngs]
        print(
            f"    {bins[k]:2d}-{bins[k] + 10:2d} deg: "
            + " ".join(f"{q:.2e}" for q in pr)
        )
        continue
        print(
            f"    {bins[k]:2d}-{bins[k] + 10:2d} deg: per ring bond {absorbed[k] / max(cnt, 1):.3e}   peak omega {f[np.argmax(sp[1:]) + 1]:.2f}"
        )


if __name__ == "__main__":
    main()
