import sys
import time

import numpy as np

from rule import Ops, Rule

o = Ops(32)
r = Rule(o, "lamb2", 1.0, 100)
A0 = float(sys.argv[1]) * np.load("l2_untw_c100.npy")
A, Pi = A0.copy(), -r.M(A0)
H0, n0, B0 = r.energy(A, Pi), A0 @ A0, (o.C @ A0) @ (o.C @ A0)
t0 = time.time()
print(
    f"ring x{sys.argv[1]} alone, cap 100: c = <A, A0>/|A0|^2 (-1 = flipped ring), B2 = |CA|^2 / start, Pi2 = |Pi|^2 / start |CA|^2",
    flush=True,
)
for s in range(int(float(sys.argv[2]) / 0.01) + 1):
    if s % 50 == 0:
        B = o.C @ A
        print(
            f"  t {s * 0.01:5.1f}: c {A @ A0 / n0:+.3f}, B2 {B @ B / B0:.3f}, Pi2 {Pi @ Pi / B0:.3f}, energy change {(r.energy(A, Pi) - H0) / abs(H0):+.1e} | {time.time() - t0:.0f}s",
            flush=True,
        )
    A, Pi = r.step(A, Pi, 0.01)
