from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bloch import bloch, cells
from flips import HEX, Lattice
from leapfrog import incidence

OUT = Path(__file__).resolve().parent.parent / "fig"
OUT.mkdir(exist_ok=True)
BLUE, ORANGE, AQUA, GRAY, INK, INK2 = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#9c9c9c",
    "#1f1f1f",
    "#6b6b6b",
)
plt.rcParams.update(
    {
        "axes.edgecolor": GRAY,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.6,
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 2,
    }
)
DIRS = {
    "[100]": ((1, 0, 0), BLUE),
    "[110]": ((1, 1, 0), ORANGE),
    "[111]": ((1, 1, 1), AQUA),
}


def dispersion():
    plaqs = cells()
    ks = np.linspace(0.01, 2.2, 120)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, (d, col) in DIRS.items():
        u = np.array(d, float) / np.linalg.norm(d)
        W = np.array(
            [
                np.sqrt(
                    np.maximum(
                        np.linalg.eigvalsh(
                            (lambda C: C.conj().T @ C)(bloch(kk * u / 2, plaqs))
                        ),
                        0,
                    )
                )
                for kk in ks
            ]
        )
        ax[0].plot(ks, W[:, 2], color=col, label=f"photon branch {name}")
        ax[0].plot(ks, W[:, 4:].mean(1), color=col, ls=":", lw=1.5)
        ax[1].plot(2 * np.pi / ks, W[:, 2] / ks, color=col, label=name)
    ax[0].plot(
        ks,
        np.sqrt(1.5) * ks,
        color=GRAY,
        ls="--",
        lw=1,
        label="continuum, speed sqrt(3/2)",
    )
    ax[0].text(
        0.05,
        5.05,
        "gapped band (4 modes, dotted), omega ~ sqrt(24)",
        color=INK2,
        fontsize=9,
    )
    ax[0].text(1.5, 0.15, "2 static (Gauss) modes at 0", color=INK2, fontsize=9)
    ax[0].set(
        xlabel="wavenumber k (1/cell)",
        ylabel="frequency omega",
        ylim=(-0.1, 5.4),
        title="Kelvin pairing, 24-plaquette curl: modes",
    )
    ax[0].legend(frameon=False, fontsize=8, loc="center right")
    ax[1].axhline(np.sqrt(1.5), color=GRAY, ls="--", lw=1)
    ax[1].set(
        xscale="log",
        xlabel="wavelength (cells)",
        ylabel="speed omega/k",
        title="Photon speed vs wavelength and direction",
        xlim=(3, 300),
    )
    ax[1].legend(frameon=False, title="direction", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "dispersion.png", dpi=150)


def photon_mode():
    n = 16
    lat = Lattice(n, 0)
    C = incidence(lat)
    CT = C.T.tocsr()
    plaqs = cells()
    k = np.array([2 * np.pi / n / 2, 0, 0])
    Ck = bloch(k, plaqs)
    w2, V = np.linalg.eigh(Ck.conj().T @ Ck)
    w = np.sqrt(w2[2])
    ph = np.exp(1j * (lat.ev.astype(float) @ k))
    Ec = (ph[:, None] * V[:, 2][None, :]).ravel()
    E, B = Ec.real.copy(), (C @ Ec / (1j * w)).real
    dt, P = 0.05, 2 * np.pi / w
    times = [0, P / 4, P / 2, 3 * P / 4]
    snaps, t, s = [], 0.0, 0
    for tt in times:
        while t < tt - 1e-9:
            B -= dt * (C @ E)
            E += dt * (CT @ B)
            t += dt
        v = (E.reshape(lat.m, 8) @ np.array(HEX, float)).reshape(n, n, n, 3)
        snaps.append(v[:, :, 0].copy())
    comp = int(np.argmax([np.abs(snaps[0][..., c]).max() for c in range(3)]))
    vmax = max(np.abs(s[..., comp]).max() for s in snaps)
    fig, ax = plt.subplots(1, 4, figsize=(12, 3.4), sharey=True)
    for a, s, tt in zip(ax, snaps, times):
        im = a.imshow(
            s[..., comp].T,
            origin="lower",
            cmap="RdBu_r",
            vmin=-vmax,
            vmax=vmax,
            extent=(0, n, 0, n),
        )
        a.set(title=f"t = {tt / P:.2f} period", xlabel="x (cells), travel ->")
        a.grid(False)
    ax[0].set_ylabel("y (cells)")
    fig.colorbar(im, ax=ax, shrink=0.8, label=f"transverse field E_{'xyz'[comp]}")
    fig.suptitle(
        "One photon period (lambda = 16 cells) in the periodic box: the pattern shifts by a quarter "
        "wavelength per quarter period",
        fontsize=10,
        color=INK,
    )
    fig.savefig(OUT / "photon_mode.png", dpi=150, bbox_inches="tight")


def antenna():
    n = 32
    lat = Lattice(n, 0)
    C = incidence(lat)
    CT = C.T.tocsr()
    c = n // 2
    base = np.array([2 * c] * 3)
    a, b = np.array((1, 1, 1)), np.array((1, 1, -1))
    e0, o, e1 = lat.eidx(base), lat.oidx(base + a), lat.eidx(base + a - b)
    hop = np.zeros(C.shape[1])
    hop[e0 * 8 + int(np.flatnonzero(lat.onb[e0] == o)[0])] = -1
    hop[e1 * 8 + int(np.flatnonzero(lat.onb[e1] == o)[0])] = 1
    T, dt, tend = 8.0, 0.25, 96.0
    E = np.zeros(C.shape[1])
    B = np.zeros(C.shape[0])
    acc = np.zeros((n, n))
    cnt = 0
    w = 2 * np.pi / T
    for s in range(int(tend / dt)):
        t = s * dt
        E -= dt * w * np.cos(w * t) * hop
        B -= dt * (C @ E)
        E += dt * (CT @ B)
        if t > tend - 2 * T:
            sq = (E.reshape(lat.m, 8) ** 2).sum(1).reshape(n, n, n)
            acc += sq[:, c, :]
            cnt += 1
    acc /= cnt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    im = ax[0].imshow(
        np.log10(acc.T + 1e-12),
        origin="lower",
        cmap="Blues",
        extent=(-c, c, -c, c),
        vmin=np.log10(acc.max()) - 4,
        vmax=np.log10(acc.max()),
    )
    ax[0].annotate(
        "dipole (z)",
        (0, 0),
        (5, 9),
        color=INK,
        arrowprops=dict(arrowstyle="->", color=INK),
    )
    ax[0].set(
        xlabel="x (cells)",
        ylabel="z (cells)",
        title="Cycling monomer pair, T = 8: time-averaged E^2 (log)",
    )
    ax[0].grid(False)
    fig.colorbar(im, ax=ax[0], shrink=0.85, label="log10 E^2")
    Ts = np.array([6, 8, 12, 16, 24])
    P = np.array([2.41e-1, 6.46e-2, 3.85e-2, 3.76e-3, 1.75e-3])
    ax[1].loglog(
        Ts, P, "o-", color=BLUE, ms=8, label="measured, shell 7-12 cells (fit T^-3.6)"
    )
    ax[1].loglog(
        Ts, P[0] * (Ts / Ts[0]) ** -4.0, color=GRAY, ls="--", lw=1, label="Larmor, T^-4"
    )
    ax[1].set(
        xlabel="cycle period T",
        ylabel="radiated energy in shell",
        title="Emission vs cycle period (preliminary)",
    )
    ax[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "antenna.png", dpi=150)


if __name__ == "__main__":
    dispersion()
    print("dispersion.png", flush=True)
    photon_mode()
    print("photon_mode.png", flush=True)
    antenna()
    print("antenna.png", flush=True)
