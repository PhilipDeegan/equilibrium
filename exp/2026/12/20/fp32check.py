import ehlat
import numpy as np

m, lam, dt = 64, 8.0, 0.4
wid = 0.6 * lam
d = m / 4
for dtype in (np.float64, np.float32):
    A1, v1 = ehlat.packet(m, lam, wid, (m / 2 - d, m / 2, m / 2), 0, 2, 0.1, dt)
    A2, v2 = ehlat.packet(m, lam, wid, (m / 2, m / 2 - d, m / 2), 1, 2, 0.1, dt)
    c = lambda t: tuple(x.astype(dtype) for x in t)
    A1, v1, A2, v2 = c(A1), c(v1), c(A2), c(v2)
    n = int(round(2 * d / dt))
    for g in (0.0, 1.0):
        La, ea = ehlat.run(A1, v1, g, dt, n)
        Lb, eb = ehlat.run(A2, v2, g, dt, n)
        Lab, eab = ehlat.run(
            tuple(A1[k] + A2[k] for k in range(3)),
            tuple(v1[k] + v2[k] for k in range(3)),
            g,
            dt,
            n,
        )
        cross = ehlat.diff_energy([Lab, La, Lb], [1, -1, -1]) / eab[0]
        print(
            f"{np.dtype(dtype).name} g {g}: crossing share {cross:.4e}, linear-energy drift {(Lab.lin_energy() - eab[0]) / eab[0]:+.2e}, dtype kept {Lab.A[0].dtype}",
            flush=True,
        )
