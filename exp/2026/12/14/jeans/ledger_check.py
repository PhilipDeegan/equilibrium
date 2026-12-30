import itertools
import numpy as np
from cube import geometry

n, dt, M, qc = 20, 0.25, 4, 0.3
C, bpos, ev, od, ppos = geometry(n)
CT = C.T.tocsr()
L = np.array([12, 13, 14.0])
lo = (n - L) / 2
hi = lo + L
ins = lambda p: np.all((p > lo) & (p < hi), axis=1)
cav = ins(ev) & ins(od)
frozen = ~cav
el = np.where(cav & np.any((bpos - lo < 1.5) | (hi - bpos < 1.5), axis=1))[0]
K = len(el)
rng = np.random.default_rng(1)
rates = rng.uniform(0.5, 0.9, K)[:, None] * np.arange(1, M + 1)
E = CT @ np.where(ins(ppos), rng.standard_normal(C.shape[0]), 0.0)
E[frozen] = 0
B = np.zeros(C.shape[0])
x = rng.standard_normal((K, M)) * 0.3
v = rng.standard_normal((K, M)) * 0.3


def terms():
    return np.array(
        [
            0.5 * (E @ E + B @ B) + 0.5 * (v * v + (rates * x) ** 2).sum(),
            dt * B @ (C @ E),
            dt * (rates**2 * x * v).sum(),
            dt * qc * E[el] @ v.sum(1),
        ]
    )


rec = []
for s in range(4000):
    B -= dt * (C @ E)
    E += dt * (CT @ B)
    E[frozen] = 0
    E[el] -= dt * qc * v.sum(1)
    v += dt * (qc * E[el][:, None] - rates**2 * x)
    x += dt * v
    rec.append(terms())
R = np.array(rec)
for c in itertools.product([-0.5, 0, 0.5], repeat=3):
    H = R[:, 0] + R[:, 1:] @ np.array(c)
    print(c, f"spread {(H.max() - H.min()) / H.mean():.2e}")
