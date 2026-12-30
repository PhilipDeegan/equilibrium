import numpy as np
from step1d import run

N, x0, P = 9000, 1500, 8
x = np.arange(N)
reg = (x >= 3000) & (x < 3000 + 160 * P)
print(
    f"1D walk through a region of 160 periods of cell-size modulation (period {P} cells, sinusoidal, log-amplitude d); "
    f"transmitted share vs pulse wavelength; Bragg wavelength 2P = {2 * P}"
)
for d in (0.0, 0.05, 0.1, 0.2):
    ell = np.exp(d * np.sin(2 * np.pi * x / P) * reg)
    row = []
    for lam in (12, 14, 15, 16, 17, 18, 20, 24):
        pulse = np.exp(-0.5 * ((x - x0) / (12 * lam)) ** 2) * np.cos(
            2 * np.pi * x / lam
        )
        L, R = run(ell, pulse, 3600)
        row.append((lam, (L[3000 + 160 * P :] ** 2).sum() / (pulse**2).sum()))
    print(f"  d {d:.2f}: " + " ".join(f"lam {l}: {t:.3f}" for l, t in row))
