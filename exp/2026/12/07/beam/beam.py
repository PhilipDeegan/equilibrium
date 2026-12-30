import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from big_antenna import HEX, build
from bloch import bloch, cells

PLAQ = cells()
H = np.array(HEX, float)
OUT = Path(__file__).resolve().parent.parent / "fig"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9c9c9c"


def modes(kcell):
    k = kcell / 2
    Ck = bloch(k, PLAQ)
    w2, V = np.linalg.eigh(Ck.conj().T @ Ck)
    o = np.argsort(w2)
    v2, v3 = V[:, o[2]], V[:, o[3]]
    w = np.sqrt(max(w2[o[2]], 0)), np.sqrt(max(w2[o[3]], 0))
    M2, M3 = H.T @ v2, H.T @ v3

    def pol(axis):
        u = M3[axis] * v2 - M2[axis] * v3
        u = u / np.linalg.norm(u)
        m = H.T @ u
        other = 3 - axis if axis in (1, 2) else 1
        ph = m[other] / abs(m[other]) if abs(m[other]) > 0 else 1
        return u / ph

    return pol(1), pol(2), 0.5 * (w[0] + w[1]), k


def site_vec(E, n):
    return (E.reshape(n**3, 8) @ H).reshape(n, n, n, 3)


def leap(C, CT, E, B, dt, steps, cb=None):
    for s in range(steps):
        B -= dt * (C @ E)
        E += dt * (CT @ B)
        if cb:
            cb(s + 1, E, B)
    return E, B


def circular(n=16, m=1, dt=0.05):
    C, r = build(n)
    CT = C.T.tocsr()
    kcell = np.array([2 * np.pi / n * m, 0, 0])
    uz, uy, w, k = modes(kcell)
    ph = np.exp(1j * (r.astype(float) @ k))
    u = (uy + 1j * uz) / np.sqrt(2)
    Ec = (ph[:, None] * u[None, :]).ravel()
    E = Ec.real.copy()
    B = (C @ Ec / (1j * w)).real
    P = 2 * np.pi / w
    steps = int(2 * P / dt)
    site = (0, n // 2, n // 2)
    rec = []

    def cb(s, E, B):
        v = site_vec(E, n)[site]
        rec.append((s * dt, v[1], v[2]))

    leap(C, CT, E, B, dt, steps, cb)
    rec = np.array(rec)
    ang = np.unwrap(np.arctan2(rec[:, 2], rec[:, 1]))
    rate = np.polyfit(rec[:, 0], ang, 1)[0]
    mag = np.hypot(rec[:, 1], rec[:, 2])
    print(
        f"1. circular: lambda {n / m:.0f} cells, omega {w:.4f}; field at a fixed cell rotates at {rate:.4f} rad per "
        f"unit time (omega {w:.4f}), turns per period {rate / w:.4f}; |E_perp| spread {mag.std() / mag.mean():.2e}",
        flush=True,
    )
    return rec, w


def beam(n, m, w0, dt=0.1, zr_max=2.0):
    t0 = time.time()
    C, r = build(n)
    CT = C.T.tocsr()
    lam = n / m
    kx = 2 * np.pi / lam
    pos = r.astype(float) / 2
    c = n / 2
    Ec = np.zeros(8 * n**3, complex)
    F = np.zeros(8 * n**3, complex)
    amax = int(np.ceil(3 * n / (np.pi * w0)))
    for a in range(-amax, amax + 1):
        for b in range(-amax, amax + 1):
            ky, kz = 2 * np.pi * a / n, 2 * np.pi * b / n
            g = np.exp(-(ky**2 + kz**2) * w0**2 / 4) * np.exp(-1j * (ky + kz) * c)
            if abs(g) < 1e-4:
                continue
            uz, uy, w, k = modes(np.array([kx, ky, kz]))
            ph = np.exp(1j * (r.astype(float) @ k))
            Ec += g * (ph[:, None] * uz[None, :]).ravel()
            F += g * (ph[:, None] * uz[None, :]).ravel() / (1j * w)
    E = Ec.real.copy()
    B = (C @ F).real
    zr = np.pi * w0**2 / lam
    v = 1.2247
    steps = int(zr_max * zr / v / dt)
    Y, Z = pos[:, 1] - c, pos[:, 2] - c
    rows = []

    def width(E):
        e2 = (E.reshape(n**3, 8) ** 2).sum(1)
        return 2 * np.sqrt(0.5 * (e2 @ (Y**2 + Z**2)) / e2.sum())

    rows.append((0.0, width(E)))
    every = max(1, steps // 8)

    def cb(s, E, B):
        if s % every == 0:
            rows.append((s * dt * v, width(E)))

    leap(C, CT, E, B, dt, steps, cb)
    rows = np.array(rows)
    w_meas0 = rows[0, 1]
    theory = w_meas0 * np.sqrt(1 + (rows[:, 0] / (np.pi * w_meas0**2 / lam)) ** 2)
    print(
        f"2. beam lambda {lam:.0f} cells, waist {w0} cells (measured {w_meas0:.2f}, {w_meas0 / lam:.2f} lambda), "
        f"z_R {np.pi * w_meas0**2 / lam:.1f} cells; {time.time() - t0:.0f}s",
        flush=True,
    )
    for (z, wm), wt in zip(rows, theory):
        print(
            f"     distance {z:6.1f}: width {wm:6.2f}  Gaussian-beam theory {wt:6.2f}  ratio {wm / wt:.3f}",
            flush=True,
        )
    return rows, theory, lam, w_meas0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64)
    args = ap.parse_args()
    rec, w = circular()
    res = [beam(args.n, 4, w0) for w0 in (8.0, 16.0)]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    P = 2 * np.pi / w
    ax[0].plot(rec[:, 1], rec[:, 2], color=BLUE)
    ax[0].set(
        aspect="equal",
        xlabel="E_y at one cell",
        ylabel="E_z at one cell",
        title=f"Circular photon: field turns {1:.0f} time per period",
    )
    for (rows, theory, lam, w0m), col in zip(res, (ORANGE, AQUA)):
        ax[1].plot(
            rows[:, 0],
            rows[:, 1],
            "o",
            color=col,
            ms=7,
            label=f"lattice, waist {w0m:.1f} cells ({w0m / lam:.2f} lambda)",
        )
        ax[1].plot(
            rows[:, 0], theory, color=col, lw=1.5, ls="--", label="Gaussian-beam theory"
        )
    ax[1].set(
        xlabel="distance travelled (cells)",
        ylabel="beam width (cells)",
        title=f"Finite beam, lambda {res[0][2]:.0f} cells: spreading",
    )
    ax[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "beam.png", dpi=150)


if __name__ == "__main__":
    main()
