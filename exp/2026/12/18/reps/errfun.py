import numpy as np
from reps import LATS, C_of, build

DIRS = {
    "[100]": (1, 0, 0),
    "[110]": (1, 1, 0),
    "[111]": (1, 1, 1),
    "[210]": (2, 1, 0),
    "[321]": (3, 2, 1),
}


def photon(name, half, faces, s, kv):
    M = C_of(kv / s, half, faces)
    w2 = np.sort(np.linalg.eigvalsh(M.conj().T @ M).real)
    return np.sqrt(np.maximum(w2[1:3], 0))


def main():
    khs = np.geomspace(0.02, 1.2, 30)
    print(
        "Error function per representation (equal site density, exact Bloch, no time stepping): eps(kh) = omega/(c0 k) - 1 of the mean of the two",
        flush=True,
    )
    print(
        "photon branches, fitted eps = a1 x + a2 x^2 + a3 x^3 with x = (kh)^2 over kh 0.02-1.2 (30 points); split = (w2 - w1)/w fitted b1 x + b2 x^2.",
        flush=True,
    )
    print(
        "Yee reference closed form along [100]: omega = 2 sin(kh/2)/h -> a1 = -1/24 = -0.041667, a2 = +1/1920 = 0.000521.",
        flush=True,
    )
    for name in LATS:
        V, half, faces, rho, L = build(name)
        s = rho ** (1 / 3)
        c0 = photon(name, half, faces, s, 1e-4 * np.array([0, 0, 1.0])).mean() / 1e-4
        print(f"\n{name}: c0 {c0:.6f}", flush=True)
        for dn, d in DIRS.items():
            n = np.array(d, float) / np.linalg.norm(d)
            W = np.array([photon(name, half, faces, s, kh * n) for kh in khs])
            eps = W.mean(1) / (c0 * khs) - 1
            spl = (W[:, 1] - W[:, 0]) / W.mean(1)
            x = khs**2
            A = np.stack([x, x**2, x**3], 1)
            a, res, *_ = np.linalg.lstsq(A, eps, rcond=None)
            b, *_ = np.linalg.lstsq(A[:, :2], spl, rcond=None)
            fit = A @ a
            print(
                f"  {dn}: a1 {a[0]:+.6f} a2 {a[1]:+.6f} a3 {a[2]:+.7f} (max fit resid {np.abs(fit - eps).max():.1e}) | split b1 {b[0]:+.6f} b2 {b[1]:+.6f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
