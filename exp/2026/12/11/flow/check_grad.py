import numpy as np

from rule import Ops, Rule

o = Ops(6)
import sys

r = Rule(o, sys.argv[1], 0.7, cap=0.8)
rng = np.random.default_rng(1)
A, Pi = rng.normal(size=8 * o.N), rng.normal(size=8 * o.N)
dA, dPi = r.rhs(A, Pi)
for k in rng.integers(0, 8 * o.N, 4):
    e = np.zeros(8 * o.N)
    e[k] = 1e-6
    gA = (r.energy(A + e, Pi) - r.energy(A - e, Pi)) / 2e-6
    gP = (r.energy(A, Pi + e) - r.energy(A, Pi - e)) / 2e-6
    print(
        f"bond {k}: dA {dA[k]:+.6f} vs dH/dPi {gP:+.6f} | dPi {dPi[k]:+.6f} vs -dH/dA {-gA:+.6f}"
    )
