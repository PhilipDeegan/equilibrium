import argparse

import numpy as np


def run(ell, a, steps):
    Z = ell
    t = 2 * np.sqrt(Z[:-1] * Z[1:]) / (Z[:-1] + Z[1:])
    r = (Z[1:] - Z[:-1]) / (Z[:-1] + Z[1:])
    L = a.copy()
    R = np.zeros_like(a)
    for _ in range(steps):
        inR = L[:-1]
        inL = R[1:]
        L_new = np.zeros_like(L)
        R_new = np.zeros_like(R)
        L_new[1:] = t * inR - r * inL
        R_new[:-1] = r * inR + t * inL
        L, R = L_new, R_new
    return L, R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=6000)
    ap.add_argument("--ratio", type=float, default=2.0)
    ap.add_argument("--lam", type=float, default=16.0)
    a = ap.parse_args()
    N = a.N
    x = np.arange(N)
    x0, xs = 1500, 3000
    sig = 8 * a.lam
    pulse = np.exp(-0.5 * ((x - x0) / sig) ** 2) * np.cos(2 * np.pi * x / a.lam)
    steps = 2400
    sharp = ((a.ratio - 1) / (a.ratio + 1)) ** 2
    print(
        f"1D two-component walk: L moves right, R left, one cell per tick (at c locally); at each face the cell-size ratio sets "
        f"transmission / reflection (impedance Z ~ cell size; orthogonal 2x2, energy exact); pulse wavelength {a.lam:.0f} cells, "
        f"cell size x{a.ratio} across a step of width w (tanh); reflected share (sharp-step limit ((Z2-Z1)/(Z2+Z1))^2 = {sharp:.4f})"
    )
    for w in [0, 1, 2, 4, 8, 16, 32, 64]:
        prof = 0.5 * (1 + (np.tanh((x - xs) / w) if w else np.sign(x - xs + 0.5)))
        ell = np.exp(np.log(a.ratio) * prof)
        L, R = run(ell, pulse, steps)
        tot = (L**2).sum() + (R**2).sum()
        refl = (R[:xs] ** 2).sum() / tot
        print(
            f"  width {w:3d} ({w / a.lam:5.2f} wavelengths): reflected {refl:.3e} | energy kept {tot / (pulse**2).sum():.12f}"
        )
    L, R = run(np.ones(N), pulse, steps)
    print(
        f"  uniform vacuum: reflected {(R**2).sum() / (pulse**2).sum():.1e} (L, R free)"
    )


if __name__ == "__main__":
    main()
