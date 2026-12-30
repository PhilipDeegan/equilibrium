import numpy as np

from beam import build, leap, modes, site_vec

n, dt = 16, 0.05
C, r = build(n)
CT = C.T.tocsr()
uz, uy, w, k = modes(np.array([2 * np.pi / n, 0, 0]))
ph = np.exp(1j * (r.astype(float) @ k))
Ec = (ph[:, None] * ((uy + 1j * uz) / np.sqrt(2))[None, :]).ravel()
P = 2 * np.pi / w
for label, B_on in (("rotating E with its B", True), ("same rotating E, B = 0", False)):
    E = Ec.real.copy()
    B = (C @ Ec / (1j * w)).real if B_on else np.zeros(C.shape[0])
    ts, cs = [], []

    def cb(s, E, B):
        v = site_vec(E, n).sum(axis=(1, 2))
        cs.append(np.fft.fft(v, axis=0)[1, 1:])
        ts.append(s * dt)

    leap(C, CT, E, B, dt, int(2 * P / dt), cb)
    t, c = np.array(ts), np.array(cs)
    A = np.stack([np.exp(-1j * w * t), np.exp(1j * w * t)], axis=1)
    coef = np.linalg.lstsq(A, c, rcond=None)[0]
    fwd, bwd = (abs(coef) ** 2).sum(axis=1)
    rot = []
    v0 = site_vec(E, n)
    print(
        f"{label}: travelling +x {fwd / (fwd + bwd):.3f}, -x {bwd / (fwd + bwd):.3f}",
        flush=True,
    )
