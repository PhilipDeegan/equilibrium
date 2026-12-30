import sys

import numpy as np

from bloch import bloch, cells
from ops import lattice

PLAQ = cells()
n, dt = 16, 0.05
C, G, i = lattice(n)
CT = C.T.tocsr()
N = n**3
kc = np.array([2 * np.pi / n, 0, 0])
Ck = bloch(kc / 2, PLAQ)
w2, V = np.linalg.eigh(Ck.conj().T @ Ck)
o = np.argsort(w2)
u, w = V[:, o[2]], np.sqrt(w2[o[2]])
Uc = (np.exp(1j * (2 * i.astype(float) @ (kc / 2)))[:, None] * u[None, :]).ravel()
Uc /= np.abs(Uc).max()
P = 2 * np.pi / w
for a in [float(x) for x in sys.argv[1:]] or (3.5, 4.0, 5.0):
    A = a * Uc.real.copy()
    E = a * (-1j * w * Uc).real.copy()
    print(
        f"a {a}: time(periods) | plaquettes with wound flux (|F mod| crossed pi: round(F/2pi) != 0) | energy in top 1 % "
        f"sites | hottest site (x,y,z)",
        flush=True,
    )
    prev = None
    for s in range(int(120 * P / dt)):
        E -= 0.5 * dt * (CT @ np.sin(C @ A))
        A += dt * E
        E -= 0.5 * dt * (CT @ np.sin(C @ A))
        if s % int(10 * P / dt) == 0:
            F = C @ A
            wound = np.count_nonzero(np.rint(F / (2 * np.pi)))
            fw = (F + np.pi) % (2 * np.pi) - np.pi
            e = 0.5 * (E.reshape(N, 8) ** 2).sum(1) + (1 - np.cos(fw)).reshape(
                24, N
            ).sum(0)
            top = np.sort(e)[-N // 100 :].sum() / e.sum()
            hot = tuple(i[np.argmax(e)])
            print(f"   {s * dt / P:6.1f} | {wound:6d} | {top:.3f} | {hot}", flush=True)
