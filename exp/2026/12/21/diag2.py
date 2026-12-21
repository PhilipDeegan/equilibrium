import sys
import numpy as np
from pairs2 import P2, launch
from ehlat import curlT
f = float(sys.argv[1]); tau = int(sys.argv[2])
sh = (2048, 2, 2); N = int(f * 19538.0 / 2)
F = P2(sh, N, 10 ** 7, 0.0, tau, int(sys.argv[3]), int(sys.argv[4]))
launch(F, sh, 32.0, 64.0, 700, 2.0e5)
B0 = F.books()
cr, rc = F.create, F.recombine
acc = {"bulk": 0.0, "create": 0.0, "recomb": 0.0}
def wrap(fn, key):
    def g(d, gg):
        h0, l0 = F.H(), F.lost
        fn(d, gg)
        acc[key] += F.H() - h0 + (F.lost - l0)
    return g
F.create, F.recombine = wrap(cr, "create"), wrap(rc, "recomb")
for t in range(1, 1201):
    h0 = F.H()
    tau_s, F.tau = F.tau, 0
    c_s, F.create = F.create, lambda d, g: None
    P2.step(F)
    acc["bulk"] += F.H() - h0
    F.create, F.tau = c_s, tau_s
    g = curlT(F.C)
    for d in range(3):
        F.create(d, g[d])
        if F.tau:
            F.recombine(d, g[d])
    if t % 300 == 0:
        print(t, {k: f"{v / B0:.2e}" for k, v in acc.items()}, flush=True)
