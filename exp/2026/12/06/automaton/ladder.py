import argparse
import math
import time

import numpy as np

from odometer import run
from rotor import ORDERS, Lattice
from angles import DIRS


def nearest_bcc(y):
    a = 2 * np.round(y / 2)
    b = 2 * np.round((y - 1) / 2) + 1
    da = np.linalg.norm(y - a, axis=-1)
    db = np.linalg.norm(y - b, axis=-1)
    return np.where((da <= db)[..., None], a, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000000)
    args = ap.parse_args()
    res = {}
    for L in (1, 3, 9):
        n = round(args.n / L**3)
        R = (3 * 4 * n / (4 * math.pi)) ** (1 / 3)
        lat = Lattice(int(1.3 * R) + 4, ORDERS["opposites"])
        t0 = time.time()
        occ, u = run(lat, n)
        idx = np.flatnonzero(u)
        x = lat.coords(idx).astype(float)
        r = np.linalg.norm(x, axis=1)
        pred = 1.75 * (n / (math.pi * np.maximum(r, 1e-9)) + r**2 / 6 - R**2 / 2)
        res[L] = dict(
            n=n,
            R=R,
            x=x * L,
            r=r * L,
            u=u[idx] * L**2,
            pred=pred * L**2,
            lat=lat,
            occ=occ,
        )
        oc = lat.coords(np.flatnonzero(occ)).astype(float)
        rb = (3 * 4 * len(oc) / (4 * math.pi)) ** (1 / 3)
        ext = [
            (oc @ (np.array(d) / np.linalg.norm(d))).max() / rb for d in DIRS.values()
        ]
        rel = np.abs(u[idx] / pred - 1)
        print(
            f"L={L}: tokens {n}, ball radius {R:.1f} own units = {R * L:.1f} fine units, {time.time() - t0:.0f}s",
            flush=True,
        )
        edges = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24]
        cells = []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (r >= a) & (r < b) & (r < 0.8 * R)
            if m.any():
                cells.append(f"{a}-{b}:{rel[m].mean():.1e}")
        print(f"   |u/pred - 1| by r in own units: " + "  ".join(cells), flush=True)
        print(
            f"   isotropy spread {max(ext) - min(ext):.3f} relative = {(max(ext) - min(ext)) * rb * L:.2f} fine units",
            flush=True,
        )

    f = res[1]
    for L in (3, 9):
        c = res[L]
        owner = nearest_bcc(f["x"] / L) * L
        keys = {tuple(k): i for i, k in enumerate(np.round(c["x"]).astype(int))}
        sums, cnt = np.zeros(len(c["x"])), np.zeros(len(c["x"]))
        own = np.round(owner).astype(int)
        for k, val in zip(map(tuple, own), f["u"]):
            i = keys.get(k)
            if i is not None:
                sums[i] += val
                cnt[i] += 1
        ok = cnt > 0
        avg = sums[ok] / cnt[ok]
        cu, cr = c["u"][ok], c["r"][ok]
        rel = np.abs(cu / avg - 1)
        edges = [0, 1, 2, 3, 4, 6, 8, 12]
        parts = []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (cr / L >= a) & (cr / L < b) & (cr < 0.8 * c["R"] * L)
            if m.any():
                parts.append(f"{a}-{b}:{rel[m].mean():.1e}")
        print(
            f"L={L} coarse run vs fine run averaged over its blocks, |coarse/fine - 1| by r in coarse cells: "
            + "  ".join(parts),
            flush=True,
        )


if __name__ == "__main__":
    main()
