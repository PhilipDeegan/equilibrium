import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "14/jeans"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "12/07/receiver"))
from bloch import HEX
from cube import geometry


def grid_bonds(bpos, z, angle, spacing, thick):
    x, y = bpos[:, 0], bpos[:, 1]
    if angle == 0:
        s = x
    elif angle == 90:
        s = y
    elif angle == 45:
        s = (x + y) / np.sqrt(2)
    else:
        s = (x - y) / np.sqrt(2)
    ph = np.mod(s + spacing / 2, spacing) - spacing / 2
    return (np.abs(ph) < thick / 2) & (np.abs(bpos[:, 2] - z) < 0.6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--grids", default="")
    ap.add_argument("--pol", type=float, default=0.0)
    ap.add_argument("--omega", type=float, default=0.5)
    ap.add_argument("--spacing", type=float, default=4.0)
    ap.add_argument("--thick", type=float, default=2.0)
    ap.add_argument("--dspacing", type=float, default=3 * 2**0.5)
    ap.add_argument("--t", type=float, default=300.0)
    ap.add_argument("--avg", type=float, default=100.0)
    ap.add_argument("--dt", type=float, default=0.25)
    ap.add_argument("--sponge", type=float, default=8.0)
    a = ap.parse_args()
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
    zg = []
    for i, g in enumerate([v for v in a.grids.split(",") if v]):
        z = zs + 7 + 6 * i
        zg.append(z)
        frozen |= grid_bonds(
            bpos, z, int(g), a.spacing if int(g) in (0, 90) else a.dspacing, a.thick
        )
    zm0 = zs + 7 + 6 * 3 + 2
    meas = (ev[:, 2] >= zm0) & (ev[:, 2] < zm0 + 4)
    cells = np.nonzero(meas[::8])[0]
    E = np.zeros(C.shape[1])
    B = np.zeros(C.shape[0])
    acc = np.zeros(3)
    cnt = 0
    for s in range(int(a.t / dt)):
        tt = s * dt
        r = min(1.0, tt / 40)
        B -= dt * (C @ E)
        B *= dp
        E += dt * (CT @ B)
        E[src] += dt * r * np.sin(a.omega * tt) * wsrc
        E *= db
        E[frozen] = 0
        if tt >= a.t - a.avg:
            Ec = E.reshape(-1, 8)[cells]
            v = 0.5 * Ec @ H
            acc += np.array(
                [(v[:, 0] ** 2).sum(), (v[:, 1] ** 2).sum(), (v[:, 0] * v[:, 1]).sum()]
            )
            cnt += 1
    xx, yy, xy = acc / cnt
    ang = 0.5 * np.degrees(np.arctan2(2 * xy, xx - yy))
    tot = xx + yy
    print(
        f"{a.grids or 'none':>12} | pol in {a.pol:.0f} | transmitted {tot:.5e} | x share {xx / tot:.3f}, axis angle {ang:+.1f} deg | grids at z {zg} "
        f"({frozen.sum()} conductor bonds)",
        flush=True,
    )


if __name__ == "__main__":
    main()
