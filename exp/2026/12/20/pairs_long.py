import sys

from books import Q as Wfield
from pairs import PField, launch

f = float(sys.argv[1])
Qd = int(sys.argv[2])
sh = (2048, 2, 2)
x0 = 700
pk = 19538.0
N = int(f * pk / 2)
F = PField(sh, N, Qd, 0.0)
launch(F, sh, 32.0, 64.0, x0, 2.0e5)
W0 = Wfield(F.p, F.C)
out = []
for t in range(1, 9601):
    F.step()
    if t in (300, 600, 1200, 2400, 4800, 9600):
        Wf = Wfield(F.p, F.C)
        K = F.kinetic()
        out.append(
            f"{t}: books {(Wf + K) / W0:.4f} field {Wf / W0:.3f} current {K / W0:.3f}"
        )
print(f"pairs_long f {f} Qd {Qd} (periodic, no sponge): " + " | ".join(out), flush=True)
