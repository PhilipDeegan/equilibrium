import time

import numpy as np

from big_antenna import build
from bloch import bloch, cells
from ops import lattice

PLAQ = cells()
n, dt = 16, 0.05
C, G, i = lattice(n)
CT = C.T.tocsr()
kc = np.array([2 * np.pi / n, 0, 0])
Ck = bloch(kc / 2, PLAQ)
w2, V = np.linalg.eigh(Ck.conj().T @ Ck)
o = np.argsort(w2)
u, w = V[:, o[2]], np.sqrt(w2[o[2]])
ph = np.exp(1j * (2 * i.astype(float) @ (kc / 2)))
Uc = (ph[:, None] * u[None, :]).ravel()
Uc /= np.abs(Uc).max()
P = 2 * np.pi / w
print(
    f"compact field: bond angle A (period 2 pi), bond momentum E, plaquette flux F = C A; dA/dt = E, dE/dt = -C^T sin(F) "
    f"(linear limit: today's photon). Photon lambda {n} along x, omega_lin {w:.4f}; flux amplitude ~ {np.abs(C @ Uc).max():.3f} x a",
    flush=True,
)
for a in (0.1, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0):
    t0 = time.time()
    A = a * Uc.real.copy()
    E = a * (-1j * w * Uc).real.copy()
    H0 = 0.5 * E @ E + np.sum(1 - np.cos(C @ A))
    steps = int(50 * P / dt)
    zs, ts = [], []
    for s in range(steps):
        E -= 0.5 * dt * (CT @ np.sin(C @ A))
        A += dt * E
        E -= 0.5 * dt * (CT @ np.sin(C @ A))
        if s % 10 == 0:
            zs.append(np.vdot(Uc, A + 1j * E / w) / np.vdot(Uc, Uc))
            ts.append((s + 1) * dt)
    zs, ts = np.array(zs), np.array(ts)
    H1 = 0.5 * E @ E + np.sum(1 - np.cos(C @ A))
    ang = np.unwrap(np.angle(zs))
    wfit = -np.polyfit(ts[: len(ts) // 5], ang[: len(ts) // 5], 1)[0]
    keep = np.abs(zs[-50:]).mean() / a
    Fmax = np.abs(C @ A).max()
    e_site = (E.reshape(-1, 8) ** 2).sum(1)
    peak = e_site.max() / e_site.mean()
    print(
        f"  a {a:4.1f}: omega {wfit:.4f} ({wfit / w - 1:+.3f}), kept in mode after 50 periods {keep:.3f}, max |flux| "
        f"{Fmax:.2f} (pi = 3.14), energy drift {(H1 - H0) / H0:+.1e}, E^2 peak/mean {peak:.1f}, gauss "
        f"{np.abs(G.T @ E).max():.1e}; {time.time() - t0:.0f}s",
        flush=True,
    )
