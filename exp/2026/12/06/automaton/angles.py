import math

import numpy as np

from rotor import ORDERS, Lattice, aggregate, hop_ball

DIRS = {
    "[100]": (1, 0, 0),
    "[110]": (1, 1, 0),
    "[111]": (1, 1, 1),
    "[210]": (2, 1, 0),
    "[321]": (3, 2, 1),
}


def extents(lat, occ):
    o = np.frombuffer(bytes(occ), dtype=np.uint8).astype(bool)
    x = lat.coords(np.flatnonzero(o)).astype(float)
    n = len(x)
    rb = (3 * 4 * n / (4 * math.pi)) ** (1 / 3)
    out = {}
    for name, d in DIRS.items():
        u = np.array(d, float) / np.linalg.norm(d)
        out[name] = (x @ u).max() / rb
    return rb, out


if __name__ == "__main__":
    for n in (3000, 30000, 300000):
        half = int(1.3 * (3 * 4 * n / (4 * math.pi)) ** (1 / 3)) + 4
        lat = Lattice(half, ORDERS["opposites"])
        occ, _, _ = aggregate(lat, n, "seq")
        rb, e = extents(lat, occ)
        rh, eh = extents(lat, hop_ball(lat, n))
        spread = max(e.values()) - min(e.values())
        spread_h = max(eh.values()) - min(eh.values())
        print(
            f"n={n:6d} r_ball={rb:5.1f} | rotor extent/r_ball "
            + " ".join(f"{k}:{v:.3f}" for k, v in e.items())
            + f" spread {spread:.3f} (x r_ball = {spread * rb:.2f} units) | hop ball spread {spread_h:.3f}",
            flush=True,
        )
