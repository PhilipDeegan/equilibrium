import numpy as np
from scipy.sparse import csr_matrix

from beam import build, modes
from big_antenna import HEX

n, dt = 32, 0.1
C, r = build(n)
CT = C.T.tocsr()
H = [tuple(h) for h in HEX]


def pairs(spacing):
    rows, cols, vals = [], [], []
    j = 0
    for i in range(0, n, spacing):
        for jj in range(0, n, spacing):
            for kk in range(0, n, spacing):
                e0 = (i * n + jj) * n + kk
                e1 = (i * n + jj) * n + (kk + 1) % n
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        rows += [j, j]
                        cols += [
                            e0 * 8 + H.index((sx, sy, 1)),
                            e1 * 8 + H.index((sx, sy, -1)),
                        ]
                        vals += [-0.25, 0.25]
                j += 1
    return csr_matrix((vals, (rows, cols)), shape=(j, C.shape[1]))


uz, uy, w, k = modes(np.array([2 * np.pi / n * 2, 0, 0]))
ph = np.exp(1j * (r.astype(float) @ k))
Ec = (ph[:, None] * uz[None, :]).ravel()
E0 = 0.01 * Ec.real
B0 = 0.01 * (C @ Ec / (1j * w)).real
tend = 800.0
print(
    f"IDEALISED medium: lattice of point charges (mass m, stand-in), one every s cells, filling a periodic {n}^3 box; "
    f"wave lambda {n / 2:.0f}, vacuum omega {w:.4f}. Measured: frequencies of the launched wave in the medium "
    f"-> index n_eff = omega_vac / omega",
    flush=True,
)
import sys

for s, m in (
    eval(sys.argv[1])
    if len(sys.argv) > 1
    else ((0, 1.0), (4, 0.25), (4, 4.0), (8, 0.25), (8, 4.0))
):
    P = pairs(s) if s else csr_matrix((1, C.shape[1]))
    PT = P.T.tocsr()
    E, B = E0.copy(), B0.copy()
    v = np.zeros(P.shape[0])
    sig = []
    for st in range(int(tend / dt)):
        B -= dt * (C @ E)
        E += dt * (CT @ B) - dt * (PT @ v)
        v += dt * (P @ E) / m
        sig.append(np.vdot(Ec, E))
    sig = np.array(sig) - np.mean(sig)
    N = 16 * len(sig)
    f = -np.fft.fftfreq(N, dt) * 2 * np.pi
    S = np.abs(np.fft.fft(sig * np.hanning(len(sig)), N))
    pk = [
        i
        for i in range(1, len(S) - 1)
        if S[i] > S[i - 1] and S[i] > S[i + 1] and S[i] > 0.05 * S.max() and f[i] > 0
    ]
    pk = sorted(pk, key=lambda i: -S[i])[:3]
    desc = ", ".join(
        f"omega {f[i]:.4f} (n_eff {w / f[i]:.3f}, weight {S[i] / S.max():.2f})"
        for i in sorted(pk, key=lambda i: f[i])
    )
    lab = (
        "vacuum"
        if not s
        else f"spacing {s} ({P.shape[0]} charges), m {m} (own omega0 ~ {0.515 / np.sqrt(m):.2f})"
    )
    print(f"  {lab}: {desc}", flush=True)
