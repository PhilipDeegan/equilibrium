import argparse
import itertools
import time

import numpy as np

from ring import seed
from rule import Ops, Rule


def gradA(r, A, X):
    return r.gradX(A, X)


def gradV(r, A):
    lin = r.o.CT @ (r.o.C @ A)
    nl = r.g**2 * gradA(r, A, r.M(A))
    return lin, nl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--amps", type=float, nargs="+", default=[0.3, 1, 3, 10, 30])
    ap.add_argument("--gammas", type=float, nargs="+", default=[1, 3, 10])
    ap.add_argument("--caps", type=float, nargs="+", default=[0.1, 1, 10, np.inf])
    ap.add_argument("--twists", type=float, nargs="+", default=[0, 1])
    ap.add_argument("--kind", default="adv")
    a = ap.parse_args()
    t0 = time.time()
    o = Ops(a.n)
    print(
        "steady self-feeding balance (Pi = -g M, dA/dt = 0): force = -(C^T C A) + g^2 grad(1/2|M|^2). Per ring seed (R 6, core 1.5): "
        "cos = alignment of the self-transport pull with the rotation's restoring force (1 = same shape, can cancel), "
        "ratio = |pull| / |restoring|, resid = |restoring - pull| / |restoring| (0 = steady)",
        flush=True,
    )
    for tw in a.twists:
        for amp in a.amps:
            A = seed(o, 6, 1.5, amp, tw * amp)
            for g, cap in itertools.product(a.gammas, a.caps):
                r = Rule(o, a.kind, g, cap)
                lin, nl = gradV(r, A)
                cos = lin @ nl / (np.linalg.norm(lin) * np.linalg.norm(nl) + 1e-300)
                print(
                    f"  twist {tw:.0f} amp {amp:5.1f} g {g:4.1f} cap {cap:5.1f}: cos {cos:+.3f} ratio {np.linalg.norm(nl) / np.linalg.norm(lin):9.3e} "
                    f"resid {np.linalg.norm(lin - nl) / np.linalg.norm(lin):.3f}",
                    flush=True,
                )
    print(f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
