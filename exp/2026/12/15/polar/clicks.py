import argparse
import time

import numpy as np
from polar import HEX, geometry, grid_bonds


def field_trace(a, grids):
    n, dt = a.n, a.dt
    C, bpos, ev, od, ppos = geometry(n)
    CT = C.T.tocsr()
    H = np.array(HEX, float) / 2
    dv = np.tile(H, (n**3, 1))
    zb, zp = bpos[:, 2], ppos[:, 2]
    dz = lambda z: np.minimum(z, n - z)
    db = np.exp(-0.5 * np.clip((a.sponge - dz(zb)) / a.sponge, 0, 1) ** 2 * dt)
    dp = np.exp(-0.5 * np.clip((a.sponge - dz(zp)) / a.sponge, 0, 1) ** 2 * dt)
    zs = a.sponge + 3
    pol = np.array([np.cos(np.radians(a.pol)), np.sin(np.radians(a.pol)), 0.0])
    src = np.abs(zb - zs) < 0.3
    wsrc = dv[src] @ pol
    frozen = np.zeros(len(zb), bool)
    for i, g in enumerate([v for v in grids.split(",") if v]):
        frozen |= grid_bonds(
            bpos,
            zs + 7 + 6 * i,
            int(g),
            a.spacing if int(g) in (0, 90) else a.dspacing,
            a.thick,
        )
    zr = zs + 7 + 6 * 3 + 3
    cells = np.nonzero(np.abs(ev[::8, 2] - zr) < 0.1)[0]
    E = np.zeros(C.shape[1])
    B = np.zeros(C.shape[0])
    steps = int(a.t / dt)
    tr = np.zeros((steps, len(cells), 2))
    for s in range(steps):
        tt = s * dt
        env = np.sin(np.pi * tt / a.T) ** 2 if tt < a.T else 0.0
        B -= dt * (C @ E)
        B *= dp
        E += dt * (CT @ B)
        E[src] += dt * env * np.sin(a.omega * tt) * wsrc
        E *= db
        E[frozen] = 0
        tr[s] = (0.5 * E.reshape(-1, 8)[cells] @ H)[:, :2]
    return tr


def receivers(tr, a, theta, seed, preload=True, mode="coherent"):
    rng = np.random.default_rng(seed)
    R = tr.shape[1]
    w = a.omega
    e0 = rng.uniform(0, theta, R) if preload else np.zeros(R)
    ph = rng.uniform(0, 2 * np.pi, R)
    dr = rng.uniform(0, 2 * np.pi, R)
    amp = np.sqrt(2 * e0) / w
    u = np.stack([np.cos(dr), np.sin(dr)], 1)
    X = (amp * np.cos(ph))[:, None] * u
    V = (-amp * w * np.sin(ph))[:, None] * u
    if mode == "store":
        X[:] = 0
        V[:] = 0
    fired = np.zeros(R, bool)
    emax = np.zeros(R)
    c, sn = np.cos(w * a.dt), np.sin(w * a.dt)
    for s in range(tr.shape[0] if tr is not None else int(a.t / a.dt)):
        X, V = X * c + V * (sn / w), -X * (w * sn) + V * c
        if tr is not None:
            V += a.dt * a.g * tr[s]
        e = 0.5 * (V**2).sum(1) + 0.5 * w * w * (X**2).sum(1)
        if mode == "store":
            e = e + e0
        emax = np.maximum(emax, e)
        hit = (e >= theta) & ~fired
        fired |= hit
    return fired.mean(), emax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--pol", type=float, default=0.0)
    ap.add_argument("--omega", type=float, default=0.5)
    ap.add_argument("--spacing", type=float, default=4.0)
    ap.add_argument("--dspacing", type=float, default=3 * 2**0.5)
    ap.add_argument("--thick", type=float, default=2.0)
    ap.add_argument("--T", type=float, default=60.0)
    ap.add_argument("--t", type=float, default=150.0)
    ap.add_argument("--dt", type=float, default=0.25)
    ap.add_argument("--sponge", type=float, default=8.0)
    ap.add_argument("--g", type=float, default=1.0)
    ap.add_argument("--ratios", default="0.25,1,4,16")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--configs", default="none;0;45;0,45,90;0,90;90")
    a = ap.parse_args()
    t0 = time.time()
    traces = {c: field_trace(a, "" if c == "none" else c) for c in a.configs.split(";")}
    D = {
        c: receivers(tr, a, 1e30, 0, preload=False)[1].mean()
        for c, tr in traces.items()
    }
    print(
        f"clicks: threshold receivers (resonant 2-axis oscillators, one per cell in a plane behind the grids, {traces['none'].shape[1]} "
        f"of them), one-way readers of the field; preload: stored content uniform in [0, threshold) with random phase and direction "
        f"(context), {a.seeds} seeds; one pulse (sin^2, T {a.T}) | {time.time() - t0:.0f}s",
        flush=True,
    )
    print(
        "  delivered content per receiver from empty (= intensity measure), relative to no grid: "
        + " | ".join(f"{c} {D[c] / D['none']:.4f}" for c in D)
    )
    I = np.array([D[c] / D["none"] for c in traces])
    for mode in ("coherent", "store"):
        print(
            f"  receiver content {'in the resonant cycle itself (phase-coherent with the wave)' if mode == 'coherent' else 'in a separate store; the cycle starts empty, its uptake adds to the store'}:"
        )
        for r in [float(v) for v in a.ratios.split(",")]:
            theta = r * D["none"]
            f0 = np.mean(
                [
                    receivers(0 * traces["none"], a, theta, s, mode=mode)[0]
                    for s in range(a.seeds)
                ]
            )
            fs = (
                np.array(
                    [
                        np.mean(
                            [
                                receivers(tr, a, theta, s, mode=mode)[0]
                                for s in range(a.seeds)
                            ]
                        )
                        for tr in traces.values()
                    ]
                )
                - f0
            )
            rel = fs / fs[0]
            ok = (I > 0.01) & (I < 0.99) & (rel > 0)
            sl = np.polyfit(np.log(I[ok]), np.log(rel[ok]), 1)[0]
            print(
                f"    threshold {r:5.2f} x no-grid delivery: dark-count {f0:.4f}; clicks relative to no grid: "
                + " | ".join(f"{c} {v:.3f}" for c, v in zip(traces, rel))
                + f" | log-slope vs intensity {sl:.2f} (Born 1, amplitude 0.5)",
                flush=True,
            )


if __name__ == "__main__":
    main()
