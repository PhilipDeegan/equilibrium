import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mpmath  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent


def zero_t(n):
    return float(mpmath.zetazero(n).imag)


def zeta_zeros(n, workers):
    cache = HERE / f"zeros_{n}.npy"
    if cache.exists():
        return np.load(cache)
    t0 = time.time()
    with Pool(workers) as p:
        t = np.array(p.map(zero_t, range(1, n + 1), chunksize=20))
    np.save(cache, t)
    print(f"{n} zeros in {time.time() - t0:.0f}s", flush=True)
    return t


def unfold_zeros(t):
    # smooth zero count N(t) = theta(t)/pi + 1 (Riemann-von Mangoldt); unfolded zeros have mean spacing 1
    return np.array([float(mpmath.siegeltheta(x)) / np.pi + 1 for x in t])


def random_matrix(N, beta, rng):
    if beta == 1:
        A = rng.normal(size=(N, N))
    else:
        A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
        A /= np.sqrt(2)
    return (A + A.conj().T) / 2


def unfold_semicircle(lam, N):
    # off-diagonal E|H_ij|^2 = 1/2 for both ensembles above: semicircle radius sqrt(2N)
    x = np.clip(lam / np.sqrt(2 * N), -1, 1)
    F = 0.5 + (x * np.sqrt(1 - x * x) + np.arcsin(x)) / np.pi
    return N * F


def matrix_levels(N, beta, n_mat, rng):
    out = []
    for _ in range(n_mat):
        lam = np.linalg.eigvalsh(random_matrix(N, beta, rng))
        u = unfold_semicircle(lam, N)
        out.append(u[N // 4 : 3 * N // 4])  # bulk only, away from the edges
    return out


def spacings(levels):
    return np.concatenate([np.diff(u) for u in levels])


def pair_corr(levels, umax=3.0, bins=60):
    d = []
    for u in levels:
        for k in range(1, 8):
            dd = u[k:] - u[:-k]
            d.append(dd[dd < umax])
    d = np.concatenate(d)
    n = sum(len(u) for u in levels)
    h, e = np.histogram(d, bins=bins, range=(0, umax))
    return 0.5 * (e[1:] + e[:-1]), h / (n * (e[1] - e[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-zeros", type=int, default=2000)
    ap.add_argument("--N", type=int, default=400, help="matrix size")
    ap.add_argument("--n-mat", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    rng = np.random.default_rng(1)

    t = zeta_zeros(a.n_zeros, a.workers)
    uz = unfold_zeros(t)
    zeros = [
        uz[len(uz) // 10 :]
    ]  # skip the lowest zeros, where the log density is still changing fast
    gue = matrix_levels(a.N, 2, a.n_mat, rng)
    goe = matrix_levels(a.N, 1, a.n_mat, rng)
    poisson = [np.cumsum(rng.exponential(size=sum(len(u) for u in gue)))]

    sets = {
        "zeta zeros": zeros,
        "GUE eigenvalues": gue,
        "GOE eigenvalues": goe,
        "Poisson (uncorrelated)": poisson,
    }
    print(f"{'':24s} {'n':>6s} {'mean s':>7s} {'var s':>6s} {'P(s<0.1)':>9s}")
    for k, v in sets.items():
        s = spacings(v)
        print(
            f"{k:24s} {len(s):6d} {s.mean():7.3f} {s.var():6.3f} {np.mean(s < 0.1):9.4f}"
        )
    print(
        "Wigner surmise var s: GUE 0.178, GOE 0.273; Poisson 1. P(s<0.1): GUE ~0.0011, GOE ~0.0078, Poisson 0.095"
    )

    # figure 1: the two objects
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    n = np.arange(1, 201)
    ax[0].plot(n, np.cumsum(1.0 / n**2), label=r"$\sum_{n\leq N} 1/n^2$")
    ax[0].axhline(np.pi**2 / 6, color="k", ls="--", lw=0.8, label=r"$\zeta(2)=\pi^2/6$")
    ax[0].set_xscale("log")
    ax[0].set_xlabel("N")
    ax[0].set_title("zeta as a series (s = 2)")
    ax[0].legend()
    tt = np.linspace(0, 60, 3000)
    ax[1].plot(tt, [float(mpmath.siegelz(x)) for x in tt], lw=0.8)
    ax[1].axhline(0, color="k", lw=0.5)
    ax[1].plot(t[t < 60], 0 * t[t < 60], "o", color="C3", ms=4, label="zeros")
    ax[1].set_xlabel("t")
    ax[1].set_title(r"Z(t): real, $|Z(t)| = |\zeta(1/2+it)|$")
    ax[1].legend()
    lam = np.linalg.eigvalsh(random_matrix(2000, 2, rng)) / np.sqrt(2 * 2000)
    ax[2].hist(
        lam, bins=60, density=True, alpha=0.6, label="eigenvalues, one 2000x2000 GUE"
    )
    x = np.linspace(-1, 1, 400)
    ax[2].plot(x, 2 / np.pi * np.sqrt(1 - x * x), "k", label="semicircle")
    ax[2].set_xlabel(r"$\lambda / \sqrt{2N}$")
    ax[2].set_title("random Hermitian matrix")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "objects.png", dpi=110)

    # figure 2: the same statistics
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    s = np.linspace(0, 3.5, 400)
    for k, c in zip(sets, ("C3", "C0", "C2", "C7")):
        ax[0].hist(
            spacings(sets[k]),
            bins=50,
            range=(0, 3.5),
            density=True,
            histtype="step",
            lw=1.5,
            color=c,
            label=k,
        )
    ax[0].plot(
        s,
        32 / np.pi**2 * s**2 * np.exp(-4 * s**2 / np.pi),
        "C0--",
        lw=1,
        label=r"GUE surmise $\propto s^2$",
    )
    ax[0].plot(
        s,
        np.pi / 2 * s * np.exp(-np.pi * s**2 / 4),
        "C2--",
        lw=1,
        label=r"GOE surmise $\propto s$",
    )
    ax[0].plot(s, np.exp(-s), "C7--", lw=1, label=r"Poisson $e^{-s}$")
    ax[0].set_xlabel("spacing s (unfolded: mean 1)")
    ax[0].set_title("nearest-neighbour spacings")
    ax[0].legend(fontsize=7)
    ss = np.linspace(0, 0.6, 200)
    for k, c in zip(sets, ("C3", "C0", "C2", "C7")):
        sp = np.sort(spacings(sets[k]))
        ax[1].plot(sp, np.arange(1, len(sp) + 1) / len(sp), color=c, label=k)
    ax[1].plot(
        ss, 32 / (3 * np.pi**2) * ss**3, "C0:", lw=1, label=r"$\propto s^3$ (GUE)"
    )
    ax[1].plot(ss, np.pi / 4 * ss**2, "C2:", lw=1, label=r"$\propto s^2$ (GOE)")
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlim(0.02, 1)
    ax[1].set_ylim(1e-5, 1)
    ax[1].set_xlabel("s")
    ax[1].set_title("P(spacing < s): how hard levels repel")
    ax[1].legend(fontsize=7)
    u = np.linspace(1e-3, 3, 400)
    for k, c in (
        ("zeta zeros", "C3"),
        ("GUE eigenvalues", "C0"),
        ("Poisson (uncorrelated)", "C7"),
    ):
        x, r = pair_corr(sets[k])
        ax[2].plot(x, r, "o-", ms=2.5, lw=0.8, color=c, label=k)
    ax[2].plot(
        u,
        1 - (np.sin(np.pi * u) / (np.pi * u)) ** 2,
        "k",
        lw=1.2,
        label=r"Montgomery $1-(\sin\pi u/\pi u)^2$",
    )
    ax[2].set_xlabel("distance u between any two levels")
    ax[2].set_title("pair correlation")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(HERE / "statistics.png", dpi=110)


if __name__ == "__main__":
    main()
