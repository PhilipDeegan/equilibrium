import numpy as np

from rule import Ops

o = Ops(8)
rng = np.random.default_rng(0)
v = rng.normal(size=3)
A = o.d @ v
print("uniform flow -> site vector error", np.abs(o.u(A) - v).max())
Om = rng.normal(size=3)
X = o.pos[o.ev] + o.d / 2
print(
    "plaquette vector areas |a| values",
    np.unique(np.round(np.linalg.norm(o.a, axis=1), 6)),
)
c = o.n / 2
idx = np.all(np.abs(o.pos[o.ev] - c) < 2, axis=1)
Arot = 0.5 * np.einsum("ij,ij->i", np.cross(Om, X - c), o.d)
w = o.w(Arot)
inner = np.all(np.abs(o.pos - c) < 1.5, axis=1)
print(
    "rigid rotation u = Om x r/2 -> curl = Om; recovered",
    w[inner].mean(0),
    "expected",
    Om,
    "spread",
    w[inner].std(0).max(),
)
