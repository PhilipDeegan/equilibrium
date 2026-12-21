import sys
import numpy as np
from remain import RField
from helix import helix_A, launch
from books import Q, helicity

K = float(sys.argv[1]); mode = sys.argv[2]
sh = (1024, 2, 2); lam, sig = 32.0, 48.0
F = RField(sh, 10 ** 9, mode)
launch(F, helix_A(sh, lam, sig, 400, K * lam / (2 * np.pi), 1), -1.0)
W0 = Q(F.push(), F.C)
line = []
for k in range(1, 51201):
    F.step()
    if k in (800, 3200, 6400, 12800, 25600, 51200):
        hh, _ = helicity(F.push(), lam)
        line.append(f"{k}: W {Q(F.push(), F.C) / W0 - 1:+.2e} turns {hh:+.3f}")
print(f"longW K {K:g} {mode} (periodic 1024): " + " | ".join(line), flush=True)
