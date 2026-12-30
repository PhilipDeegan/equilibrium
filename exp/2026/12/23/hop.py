"""One hop: a quantum on one link of the free pair field (no clip), how it splits over links and triangles per step.

Tip = the excited link; after each step: share in links (W p^2) and triangles (C^2), and over the links that hold
content, the angle between (link midpoint - start midpoint) and the start link's axis (the cell diamond's opening).
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../21"))

from cconverge import FWD  # noqa: E402
from cpppair import CppPair  # noqa: E402

LV = np.array(
    [[1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1], [2, 0, 0], [0, 2, 0], [0, 0, 2]],
    float,
)
WV = np.array([3, 3, 3, 3, 1, 1, 1], float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8, help="box 2n per side")
    ap.add_argument(
        "--link", type=int, default=4, help="0-3 diagonal (W 3), 4-6 axis (W 1)"
    )
    ap.add_argument("--q", type=int, default=2 * 10**8)
    ap.add_argument("--steps", type=int, default=4)
    a = ap.parse_args()
    n = a.n
    Cp = CppPair(n, n, 1e18, 10**9, 0.0, n_threads=4)
    N = Cp.N
    L = 2 * n
    pos = np.array(Cp.al[0].leaf_pos, float)
    c = np.full(3, float(n))
    j0 = int(np.argmin(((pos - c) ** 2).sum(axis=1)))
    p = np.zeros((N, 7), np.int64)
    p[j0, a.link] = a.q
    Cp.al.set_pair_state(
        0,
        p,
        np.zeros((N, 12), np.int64),
        np.zeros((N, 3), np.int64),
        np.zeros(N, np.int64),
    )
    ax = LV[a.link] / np.linalg.norm(LV[a.link])
    m0 = pos[j0] + LV[a.link] / 2
    mids = pos[:, None, :] + LV[None, :, :] / 2  # (N, 7, 3)
    d = mids - m0
    d = (d + L / 2) % L - L / 2  # periodic minimum image
    r = np.linalg.norm(d, axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        cosang = np.abs((d @ ax) / r)
    print(
        f"hop: box {L}^3 BCC, quantum {a.q} on link {a.link} axis {LV[a.link].astype(int)} (W {WV[a.link]:.0f})"
    )
    for s in range(1, a.steps + 1):
        Cp.step(1)
        pp = Cp.arr("p").astype(float)
        CC = Cp.arr("C").astype(float)
        el = WV[None, :] * pp**2
        et = CC**2
        tot = el.sum() + et.sum()
        start = el[j0, a.link]
        rest = el.copy()
        rest[j0, a.link] = 0.0
        w = rest / max(rest.sum(), 1e-300)
        mang = np.degrees(np.arccos(np.clip((w * np.nan_to_num(cosang)).sum(), -1, 1)))
        rr = np.sqrt((w * r**2).sum())
        # by link class and distance shell
        shells = {}
        for jj, ii in zip(*np.nonzero(rest > 1e-12 * tot)):
            key = (
                round(float(r[jj, ii]), 3),
                "diag" if ii < 4 else "axis",
                round(float(np.degrees(np.arccos(min(1.0, cosang[jj, ii])))), 1),
            )
            shells[key] = shells.get(key, 0.0) + rest[jj, ii] / tot
        print(
            f" step {s}: links {el.sum() / tot:.4f} (start link {start / tot:.4f}) triangles {et.sum() / tot:.4f}; "
            f"other links: rms distance {rr:.3f}, energy-weighted |cos| angle to axis {mang:.1f} deg; "
            f"links holding content {int((rest > 1e-12 * tot).sum())}"
        )
        for k in sorted(shells, key=lambda k: (k[0], k[1], k[2]))[:14]:
            print(f"     dist {k[0]:.3f} {k[1]} at {k[2]:5.1f} deg: {shells[k]:.4f}")
        st = Cp.stats()
        print(f"     books {st['books']:.6e}")


if __name__ == "__main__":
    main()
