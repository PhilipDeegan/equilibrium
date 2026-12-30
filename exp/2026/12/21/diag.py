import sys

import numpy as np
from pairs2 import P2, launch

f = float(sys.argv[1])
tau = int(sys.argv[2])
Qd = 10**7
sh = (2048, 2, 2)
N = int(f * 19538.0 / 2)
F = P2(sh, N, Qd, 0.0, tau, 0, 100)
launch(F, sh, 32.0, 64.0, 700, 2.0e5)
B0 = F.books()
for t in range(1, 1201):
    F.step()
    if t % 50 == 0 or not np.isfinite(F.H()):
        nm = max(int(F.n[d].max()) for d in range(3))
        nmin = min(
            int(F.n[d][F.n[d] > 0].min()) if (F.n[d] > 0).any() else 0 for d in range(3)
        )
        v = max(
            (
                float(np.abs(F.J[d][F.n[d] > 0] / 100 / F.n[d][F.n[d] > 0]).max())
                if (F.n[d] > 0).any()
                else 0
            )
            for d in range(3)
        )
        Jz = max(int(np.abs(F.J[d][F.n[d] == 0]).max()) for d in range(3))
        print(
            t,
            f"H/B0 {F.H()/B0:.4f} lost {F.lost/B0:.2e} nmax {nm} nmin {nmin} max|J/n| {v:.3g} J at n=0 {Jz} pmax {max(int(np.abs(F.p[d]).max()) for d in range(3))}",
            flush=True,
        )
        if not np.isfinite(F.H()) or abs(F.H() / B0) > 10:
            break
