import numpy as np

from beam import build, modes

n, dt, A = 32, 0.1, 0.01
C, r = build(n)
CT = C.T.tocsr()
c = n // 2
from big_antenna import HEX

H = [tuple(h) for h in HEX]
e0 = (c * n + c) * n + c
hop = np.zeros(C.shape[1])
for sx in (-1, 1):
    for sy in (-1, 1):
        hop[e0 * 8 + H.index((sx, sy, 1))] -= 0.25
        hop[(e0 + 1) * 8 + H.index((sx, sy, -1))] += 0.25
uz, uy, w, k = modes(np.array([2 * np.pi / n * 2, 0, 0]))
ph = np.exp(1j * (r.astype(float) @ k))
Ec = A * (ph[:, None] * uz[None, :]).ravel()
E0 = Ec.real.copy()
B0 = (C @ Ec / (1j * w)).real
nrm = np.vdot(Ec, Ec).real
tend = 300.0
print(
    f"IDEALISED receiver (point charge, mass m, self-field restoring omega0 ~ 0.515 m^-1/2) in a periodic box "
    f"{n}^3, plane wave lambda {n / 2:.0f} cells, omega {w:.3f}, z-polarised, amplitude {A}",
    flush=True,
)
for m in (0.5, 0.8, 1.0, 1.1, 1.2, 1.4, 2.0, 4.0):
    E, B = E0.copy(), B0.copy()
    x = v = 0.0
    xs = []
    for s in range(int(tend / dt)):
        B -= dt * (C @ E)
        E += dt * (CT @ B) - dt * v * hop
        v += dt * (hop @ E) / m
        x += dt * v
        xs.append(x)
    xs = np.array(xs)
    amp = np.abs(
        xs[-int(4 * 2 * np.pi / w / dt) :] - xs[-int(4 * 2 * np.pi / w / dt) :].mean()
    ).max()
    mode = abs(np.vdot(Ec, E.astype(complex) + 1j * 0)) / nrm
    full = E - E0 * 0
    pair_e = 0.5 * m * v * v
    print(
        f"  m {m:4.1f} (omega0 ~ {0.515 / np.sqrt(m):.3f}, detuning {0.515 / np.sqrt(m) / w - 1:+.2f}): pair amplitude "
        f"{amp:.4f}, max |x| {np.abs(xs).max():.4f}",
        flush=True,
    )
