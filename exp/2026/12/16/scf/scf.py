import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "band"))
from band import theta, tick


def plen(v):
    rho = abs(v[: len(v) // 2]) ** 2 + abs(v[len(v) // 2 :]) ** 2
    rho /= rho.sum()
    return 1 / (rho**2).sum(), rho


def smooth(rho, s):
    if s <= 0:
        return rho
    k = np.fft.fftfreq(len(rho))
    return np.real(
        np.fft.ifft(np.fft.fft(rho) * np.exp(-0.5 * (2 * np.pi * k * s) ** 2))
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=512)
    ap.add_argument("--alpha", type=float, default=50.0)
    ap.add_argument("--lam", type=float, default=16.0)
    ap.add_argument("--sig", type=float, default=32.0)
    ap.add_argument("--s", type=float, default=0.0)
    ap.add_argument("--it", type=int, default=60)
    ap.add_argument("--mix", type=float, default=0.3)
    ap.add_argument("--src", default="rho")
    a = ap.parse_args()
    N = a.N
    x = np.arange(N) - N / 2
    env = np.exp(-0.5 * (x / a.sig) ** 2)
    psi = np.concatenate(
        [env * np.exp(2j * np.pi * x / a.lam), env * np.exp(-2j * np.pi * x / a.lam)]
    )
    psi /= np.linalg.norm(psi)
    zeta = np.zeros(N)
    for it in range(a.it + 1):
        L0, rho = plen(psi)
        src = (
            rho
            if a.src == "rho"
            else np.real(np.conj(psi[:N]) * psi[N:]) / (abs(psi) ** 2).sum()
        )
        target = -a.alpha * smooth(src, a.s)
        zeta = (1 - a.mix) * zeta + a.mix * target
        U = tick(theta(zeta), np.exp(0j))
        w, V = np.linalg.eig(U)
        ov = abs(V.conj().T @ psi)
        j = np.argmax(ov)
        new = V[:, j] / np.linalg.norm(V[:, j])
        L1, rho1 = plen(new)
        if it % 10 == 0 or it == a.it:
            zr = zeta - zeta.max()
            cs = np.abs(np.diff(zeta))
            print(
                f"  it {it:3d}: overlap {ov[j]:.4f}, frequency {abs(np.angle(w[j])):.4f}, participation length {L1:.1f} cells "
                f"(seed {L0:.1f}), size range x{np.exp(zr.min()):.3f}-1, max theta {theta(zeta).max():.4f}",
                flush=True,
            )
        psi = new
    rho = rho1
    c = np.argmax(smooth(rho, 4))
    prof = np.exp(zeta - zeta.max())
    print(
        "  final cell size profile around the centre (every 2 cells): "
        + " ".join(f"{prof[(c + d) % N]:.3f}" for d in range(-40, 41, 2))
    )
    print(
        "  final density (every 2 cells, x1e3): "
        + " ".join(f"{1e3 * rho[(c + d) % N]:.1f}" for d in range(-40, 41, 2))
    )


if __name__ == "__main__":
    main()
