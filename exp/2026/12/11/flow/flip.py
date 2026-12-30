import sys

import numpy as np

from parity import mirror_map
from rule import Ops, Rule


def main():
    f, cap, tend = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    kind = sys.argv[4] if len(sys.argv) > 4 else "adv"
    o = Ops(32)
    jm = mirror_map(o)
    r = Rule(o, kind, 1.0, cap)
    A0 = np.load(f)
    A, Pi = A0.copy(), -r.M(A0)
    H0 = r.energy(A, Pi)
    n0 = A0 @ A0
    print(
        f"{f}, cap {cap}: c = <A, A0>/|A0|^2 (+1 start, -1 = the axially flipped ring, the same ring with the feed reversed), "
        f"even = mirror-even (swirl) share of |A|, odd = mirror-odd (feed) share; every 1, dt 0.01",
        flush=True,
    )
    for s in range(int(round(tend / 0.01)) + 1):
        if s % 100 == 0:
            Am = np.empty_like(A)
            Am[jm] = A
            ev, od = np.linalg.norm(0.5 * (A + Am)), np.linalg.norm(0.5 * (A - Am))
            print(
                f"  t {s * 0.01:5.1f}: c {A @ A0 / n0:+.3f}, even {ev / np.linalg.norm(A):.3f}, odd {od / np.linalg.norm(A):.3f}, "
                f"|A|/|A0| {np.sqrt(A @ A / n0):.3f}, energy change {(r.energy(A, Pi) - H0) / abs(H0):+.1e}",
                flush=True,
            )
        A, Pi = r.step(A, Pi, 0.01)


if __name__ == "__main__":
    main()
