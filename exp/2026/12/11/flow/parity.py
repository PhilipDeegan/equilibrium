import sys

import numpy as np

from ops import H
from rule import Ops, Rule


def mirror_map(o):
    n = o.n
    i = o.i
    im = i.copy()
    im[:, 2] = (n - i[:, 2]) % n
    hm = H.copy()
    hm[:, 2] = -hm[:, 2]
    d_of = {tuple(h): k for k, h in enumerate(H)}
    dm = np.array([d_of[tuple(h)] for h in hm])
    s = (im[:, 0] * n + im[:, 1]) * n + im[:, 2]
    jm = np.empty(8 * o.N, int)
    for k in range(8):
        jm[np.arange(o.N) * 8 + k] = s * 8 + dm[k]
    return jm


def main():
    o = Ops(32)
    jm = mirror_map(o)
    for f in sys.argv[1:]:
        A0 = np.load(f)
        r = Rule(o, "adv", 1.0, 24)
        Am = np.empty_like(A0)
        Am[jm] = A0
        print(
            f"{f}: start mirror-even part {np.linalg.norm(0.5 * (A0 + Am)) / np.linalg.norm(A0):.4f}, odd {np.linalg.norm(0.5 * (A0 - Am)) / np.linalg.norm(A0):.2e}"
        )
        A, Pi = A0.copy(), -r.M(A0)
        for s in range(int(12 / 0.01)):
            A, Pi = r.step(A, Pi, 0.01)
        dA = A - A0
        dm = np.empty_like(dA)
        dm[jm] = dA
        ev, od = np.linalg.norm(0.5 * (dA + dm)), np.linalg.norm(0.5 * (dA - dm))
        print(
            f"  growing change by t 12 (|dA|/|A| {np.linalg.norm(dA) / np.linalg.norm(A0):.2e}): mirror-even {ev / np.linalg.norm(dA):.3f}, "
            f"mirror-odd (z -> -z flip) {od / np.linalg.norm(dA):.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
