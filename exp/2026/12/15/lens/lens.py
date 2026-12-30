import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "14/jeans"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "12/07/receiver"))
from bloch import HEX
from cube import geometry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--m", type=float, default=0.5)
    ap.add_argument("--soft", type=float, default=3.0)
    ap.add_argument("--b", type=float, default=12.0)
    ap.add_argument("--omega", type=float, default=1.0)
    ap.add_argument("--width", type=float, default=4.0)
    ap.add_argument("--T", type=float, default=40.0)
    ap.add_argument("--t", type=float, default=150.0)
    ap.add_argument("--dt", type=float, default=0.2)
    ap.add_argument("--sponge", type=float, default=8.0)
    ap.add_argument("--cases", default="none,cap,inertia,both")
    ap.add_argument("--profile", default="inv")
    ap.add_argument("--rc", type=float, default=6.0)
    ap.add_argument("--reach", type=float, default=24.0)
    ap.add_argument("--gate", type=float, default=12.0)
    ap.add_argument("--abc", default="")
    ap.add_argument("--off", type=float, default=4.0)
    ap.add_argument("--combine", default="sum")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    n, dt = a.n, a.dt
    t0 = time.time()
    C, bpos, ev, od, ppos = geometry(n)
    CT = C.T.tocsr()
    H = np.array(HEX, float) / 2
    dv = np.tile(H, (n**3, 1))
    dist = lambda p: np.min(np.minimum(p, n - p), axis=1)
    db = np.exp(-0.5 * np.clip((a.sponge - dist(bpos)) / a.sponge, 0, 1) ** 2 * dt)
    dp = np.exp(-0.5 * np.clip((a.sponge - dist(ppos)) / a.sponge, 0, 1) ** 2 * dt)
    cen = np.array([n / 2, n / 2, n / 2])
    xs, xd = a.sponge + 3, n - a.sponge - 3
    yb = cen[1] + a.b
    bodies = [(cen, a.m)]
    if a.abc:
        mA, mC = map(float, a.abc.split(","))
        bodies += [
            (np.array([xs - a.off, yb, cen[2]]), mA),
            (np.array([xd + a.off, yb, cen[2]]), mC),
        ]

    def delta(p):
        ds = [delta1(p, c, m) for c, m in bodies]
        return np.sum(ds, 0) if a.combine == "sum" else np.max(ds, 0)

    def delta1(p, c, m):
        r = np.sqrt(((p - c) ** 2).sum(1))
        if a.profile == "inv":
            return 2 * m / np.sqrt(r**2 + a.soft**2)
        if a.profile == "sect":
            return np.where(
                r < a.rc, 2 * m / a.rc * (2 - r / a.rc), 2 * m / np.maximum(r, 1e-9)
            )
        return (
            2
            * m
            / a.rc
            * np.clip(1 - r / a.reach, 0, None)
            * a.reach
            / (a.reach - a.rc)
        )

    src = np.abs(bpos[:, 0] - xs) < 0.3
    gs = np.exp(
        -0.5 * (((bpos[src, 1] - yb) ** 2 + (bpos[src, 2] - cen[2]) ** 2) / a.width**2)
    )
    pol = np.array([0.0, 0.0, 1.0])
    wsrc = (dv[src] @ pol) * gs
    det = np.abs(ev[::8, 0] - xd) < 0.1
    back = np.abs(ev[::8, 0] - (xs - 2)) < 0.1
    dcells = np.nonzero(det)[0]
    bcells = np.nonzero(back)[0]
    yz = ev[::8][dcells][:, 1:]
    print(
        f"bodies {[(tuple(np.round(c, 1)), m) for c, m in bodies]}, combine {a.combine}; delta at source {delta(np.array([[xs, yb, cen[2]]]))[0]:.4f}, "
        f"at detector {delta(np.array([[xd, yb, cen[2]]]))[0]:.4f}; along the line y = yb: "
        + " ".join(
            f"x{x:.0f}:{d:.4f}"
            for x, d in zip(
                range(int(xs), int(xd) + 1, 6),
                delta(
                    np.array([[x, yb, cen[2]] for x in range(int(xs), int(xd) + 1, 6)])
                ),
            )
        )
    )
    print(
        f"profile {a.profile} (rc {a.rc}, reach {a.reach}), b {a.b}: delta at r 6/12/18/24 = "
        + " ".join(
            f"{d:.4f}"
            for d in delta(cen + np.array([[r, 0, 0] for r in (6, 12, 18, 24)]))
        )
    )
    print(
        f"lens: lattice field {n}^3, point mass at the centre as a medium: delta = 2m/sqrt(r^2+{a.soft:g}^2), m {a.m} (= GM/c^2 in cells); "
        f"beam (pencil, width {a.width:g}, omega {a.omega}) launched at x {xs:.0f} with impact parameter b {a.b:g}, read at x {xd:.0f} "
        f"({xd - cen[0]:.0f} past the mass); cases: capacity 1+delta on bonds / inertia 1+delta on loops / both | {time.time() - t0:.0f}s",
        flush=True,
    )
    res = {}
    for case in a.cases.split(","):
        eps = 1 + (delta(bpos) if case in ("cap", "both") else 0)
        mu = 1 + (delta(ppos) if case in ("inertia", "both") else 0)
        E = np.zeros(C.shape[1])
        B = np.zeros(C.shape[0])
        dose = np.zeros(len(dcells))
        bdose = 0.0
        nsteps = int(a.t / dt)
        Dt = np.zeros(nsteps)
        St = np.zeros(nsteps)
        Bg = np.zeros(nsteps)
        wz = (H @ pol)[None, :]
        for s in range(int(a.t / dt)):
            tt = s * dt
            env = np.sin(np.pi * tt / a.T) ** 2 if tt < a.T else 0.0
            B -= dt * (C @ E)
            B *= dp
            E += dt * (CT @ (B / mu)) / eps
            E[src] += dt * env * np.sin(a.omega * tt) * wsrc
            E *= db
            Ec = E.reshape(-1, 8)
            dose += (Ec[dcells] ** 2).sum(1)
            bdose += (Ec[bcells] ** 2).sum()
            Dt[s] = (Ec[dcells] ** 2).sum()
            St[s] = (Ec[dcells] * wz).sum()
            Bg[s] = (Ec[bcells] ** 2).sum()
        cy = (dose * yz[:, 0]).sum() / dose.sum()
        tg = np.arange(nsteps) * dt
        tarr = (Dt * tg).sum() / Dt.sum()
        F = np.abs(np.fft.rfft(St, 16 * nsteps)) ** 2
        w = 2 * np.pi * np.fft.rfftfreq(16 * nsteps, dt)
        wbar = (F * w).sum() / F.sum()
        wpk = w[np.argmax(F)]
        late = tg > a.T + a.gate
        res[case] = (cy, dose.sum(), bdose, tarr, wbar, wpk, Bg[late].sum() * dt)
        print(
            f"  {case:>8}: arrival time {tarr:.3f}, frequency mean {wbar:.5f} peak {wpk:.5f} (source {a.omega}), late back-plane dose "
            f"(t > {a.T + a.gate:g}) {res[case][6]:.4e}",
            flush=True,
        )
        print(
            f"  {case:>8}: centroid y at detector {cy - cen[1]:+.3f} (launched at {a.b:+.1f}) | through {dose.sum():.4e} | back at source {bdose:.4e} "
            f"| {time.time() - t0:.0f}s",
            flush=True,
        )
    y0 = res["none"][0]
    L = xd - cen[0]
    xx = np.linspace(xs, xd, 4001)
    path = np.trapezoid(
        delta(np.stack([xx, np.full_like(xx, yb), np.full_like(xx, cen[2])], 1)), xx
    )
    c0 = (xd - xs) / (res["none"][3] - a.T / 2)
    print(
        f"  straight-line excess path at b: int delta dx = {path:.3f} cells; lattice speed from 'none' ~ {c0:.4f} cells/time "
        f"-> expected delay: one of eps/mu ~ {path / 2 / c0:.3f}, both ~ {path / c0:.3f}"
    )
    for case in res:
        if case == "none":
            continue
        print(
            f"  {case:>8}: delay {res[case][3] - res['none'][3]:+.3f} | frequency ratio mean {res[case][4] / res['none'][4]:.5f} peak "
            f"{res[case][5] / res['none'][5]:.5f} | late back-plane excess {res[case][6] - res['none'][6]:+.3e} (none {res['none'][6]:.3e})"
        )
    for case in res:
        if case == "none":
            continue
        dy = res[case][0] - y0
        print(
            f"  {case:>8}: shift {dy:+.3f} cells -> deflection ~ {-dy / L:.4f} rad (point-mass GR 4m/b = {4 * a.m / a.b:.4f}, half 2m/b = "
            f"{2 * a.m / a.b:.4f}) | back-scatter excess {res[case][2] - res['none'][2]:+.3e}"
        )


if __name__ == "__main__":
    main()
