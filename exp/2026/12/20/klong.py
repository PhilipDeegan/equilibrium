import sys

import numpy as np
from kelvinpair import WSTAR
from kelvintok import KPair, launch


def Q(P):
    cp = P.curl(P.p)
    a = sum(
        float(
            (WSTAR[:, None, None, None] * P.p[q].astype(float) ** 2).sum()
            + (P.C[q].astype(float) ** 2).sum()
        )
        for q in range(2)
    )
    b = sum(float((P.C[q].astype(float) * cp[q]).sum()) for q in range(2))
    return a - 0.5 * b


K = float(sys.argv[1])
mode = sys.argv[2]
P = KPair((256, 1, 1), mode)
x0 = 256
launch(
    P, lambda x: np.exp(-((x - x0) ** 2) / (2 * 16.0**2)), np.array([0, 1.0, 0]), K * 16
)
W0 = Q(P)
line = []
for k in range(1, 25601):
    P.step()
    if k in (400, 1600, 3200, 6400, 12800, 25600):
        line.append(f"{k}: {Q(P) / W0 - 1:+.2e}")
print(
    f"klong K {K:g} {mode} (Kelvin, periodic 512 sublattice steps; invariant W = sum w p^2 + |C|^2 - C.Dp/2, exact to 6e-16 "
    f"unrounded): W drift " + " | ".join(line),
    flush=True,
)
