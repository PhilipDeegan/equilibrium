import numpy as np

from bloch import bloch, cells
from model import PairGauge

PLAQ = cells()
n, dt = 16, 0.05
print(
    "photon in a uniform pair background (psi = sqrt(n0), kappa 1, g 0.1): measured omega^2 vs predicted "
    "omega_0^2 + M^2, M^2 = 2 kappa q^2 n0 (light acquires a gap where the pair field is present)",
    flush=True,
)
for q in (0.0, 0.2, 0.4):
    for n0 in (1.0, 0.25):
        m = PairGauge(n, kappa=1.0, g=0.1, n0=n0, q=q)
        kc = np.array([2 * np.pi / n, 0, 0])
        Ck = bloch(kc / 2, PLAQ)
        w2, V = np.linalg.eigh(Ck.conj().T @ Ck)
        u = V[:, np.argsort(w2)[2]]
        w0sq = np.sort(w2)[2]
        Uc = (
            np.exp(1j * (2 * m.i.astype(float) @ (kc / 2)))[:, None] * u[None, :]
        ).ravel()
        A = 1e-3 * Uc.real
        E = np.zeros_like(A)
        psi = np.sqrt(n0) * np.ones(2 * m.N, complex)
        ts, xs = [], []
        T = 120.0
        for s in range(int(T / dt)):
            A, E, psi = m.step(A, E, psi, dt)
            ts.append((s + 1) * dt)
            xs.append(np.vdot(Uc, A).real)
        xs = np.array(xs)
        f = np.fft.rfftfreq(len(xs) * 16, dt) * 2 * np.pi
        S = np.abs(np.fft.rfft(xs * np.hanning(len(xs)), len(xs) * 16))
        w = f[np.argmax(S)]
        pred = w0sq + 2 * q * q * n0
        print(
            f"  q {q} n0 {n0}: omega^2 measured {w * w:.4f}, predicted {pred:.4f} (vacuum {w0sq:.4f}); "
            f"|psi|^2 drift {np.abs(np.abs(psi) ** 2 - n0).max():.1e}",
            flush=True,
        )
