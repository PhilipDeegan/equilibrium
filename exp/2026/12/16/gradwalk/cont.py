import numpy as np
from scipy.integrate import solve_ivp


def refl(k, w, ratio=2.0):
    kap = lambda x: np.log(ratio) / (4 * w) / np.cosh(x / w) ** 2
    f = lambda x, y: [
        1j * k * y[0] + 1j * kap(x) * y[1],
        -1j * k * y[1] - 1j * kap(x) * y[0],
    ]
    X = 12 * w + 2
    s = solve_ivp(f, [X, -X], [1 + 0j, 0j], rtol=1e-11, atol=1e-14)
    a, b = s.y[:, -1]
    return abs(b / a) ** 2


def main():
    lat = {
        0.125: [9.237e-3, 1.788e-2, 2.084e-2],
        0.25: [2.767e-4, 5.416e-4, 6.320e-4],
        0.375: [4.958e-6, 9.593e-6, 1.117e-5],
        0.5: [7.311e-8, 1.396e-7, 1.621e-7],
    }
    N = np.array([8, 16, 32])
    print(
        "continuum reference: dL/dt + dL/dx = i kap R, dR/dt - dR/dx = i kap L, kap = |d ln(size)/dx| / 2 (same rule as the walk),"
        " tanh step x2, packet spectrum Gaussian (sigma = 3 wavelengths); lattice at 8/16/32 cells per wavelength"
    )
    for u, Rl in lat.items():
        k0, sk = 2 * np.pi, 1 / 3.0
        ks = np.linspace(k0 - 5 * sk, k0 + 5 * sk, 201)
        wt = np.exp(-0.5 * ((ks - k0) / sk) ** 2)
        Rc = (np.array([refl(k, u) for k in ks]) * wt).sum() / wt.sum()
        e = np.abs(np.array(Rl) - Rc) / Rc
        p = np.log(e[1] / e[2]) / np.log(2)
        n1 = 32 * (e[2] / 0.01) ** (1 / p)
        print(
            f"  width {u:5.3f} wavelengths: continuum {Rc:.4e} (monochromatic {refl(k0, u):.4e}) | lattice rel. error "
            f"{e[0]:.3f} {e[1]:.3f} {e[2]:.3f} -> order {p:.2f}; 1 % at ~{n1:.0f} cells per wavelength "
            f"(~{n1 * u:.0f} cells across the gradient)"
        )


if __name__ == "__main__":
    main()
