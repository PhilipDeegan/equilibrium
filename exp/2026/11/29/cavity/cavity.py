"""Deterministic test: level statistics of a wave on the Kelvin lattice in a cavity, no random numbers anywhere.
box (integrable) -> Poisson; box with an off-centre spherical obstacle (Sinai-like, chaotic) -> GOE;
the same with a uniform field (Peierls phases) -> GUE (Bohigas-Giannoni-Schmit)."""

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
KELVIN = np.concatenate(
    [
        np.eye(3),
        -np.eye(3),
        np.array(
            [[i, j, k] for i in (-0.5, 0.5) for j in (-0.5, 0.5) for k in (-0.5, 0.5)]
        ),
    ]
)
CUBIC = np.concatenate([np.eye(3), -np.eye(3)])


def sites(L, lattice, obstacle):
    g = np.indices(tuple(int(np.ceil(x)) + 1 for x in L)).reshape(3, -1).T.astype(float)
    pts = [g, g + 0.5] if lattice == "kelvin" else [g]
    p = np.concatenate(pts)
    inside = np.all((p > 0) & (p < np.asarray(L)), 1)
    if obstacle is not None:
        c, r = obstacle
        inside &= np.linalg.norm(p - np.asarray(c), axis=1) > r
    return p[inside]


def hamiltonian(p, lattice, B):
    """H = -sum over neighbour hops e^{i theta}, theta = (1/2)(B x r_mid).(r2 - r1) (symmetric gauge)"""
    key = {tuple(np.round(2 * x).astype(int)): i for i, x in enumerate(p)}
    offs = KELVIN if lattice == "kelvin" else CUBIC
    rows, cols, vals = [], [], []
    for i, x in enumerate(p):
        for d in offs:
            j = key.get(tuple(np.round(2 * (x + d)).astype(int)))
            if j is None:
                continue
            mid = x + d / 2
            rows.append(i)
            cols.append(j)
            vals.append(-np.exp(0.5j * np.dot(np.cross(B, mid), d)))
    H = np.zeros((len(p), len(p)), complex)
    H[rows, cols] = vals
    assert np.allclose(H, H.conj().T)
    return H


def ratios(E):
    s = np.diff(E)
    a, b = s[:-1], s[1:]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.minimum(a, b) / np.maximum(a, b)
    return r[np.isfinite(r)]


def unfold(E, deg=9):
    n = np.arange(len(E))
    x = (E - E.mean()) / E.std()
    return np.polyval(np.polyfit(x, n, deg), x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--L", type=float, nargs=3, default=[13.0, 14.3, 15.7], help="box sides (cells)"
    )
    ap.add_argument(
        "--obstacle",
        type=float,
        nargs=4,
        default=[5.1, 6.4, 8.3, 4.2],
        help="sphere centre xyz, radius",
    )
    ap.add_argument(
        "--B",
        type=float,
        nargs="+",
        default=[0.0, 0.003, 0.01, 0.03, 0.1],
        help="field strengths",
    )
    ap.add_argument("--Bdir", type=float, nargs=3, default=[0.31, 0.57, 0.76])
    ap.add_argument(
        "--window",
        type=float,
        nargs=2,
        default=[0.03, 0.40],
        help="fraction of the spectrum, from the bottom",
    )
    a = ap.parse_args()
    t0 = time.time()
    bdir = np.asarray(a.Bdir) / np.linalg.norm(a.Bdir)
    obst = (a.obstacle[:3], a.obstacle[3])
    area = np.mean([a.L[0] * a.L[1], a.L[1] * a.L[2], a.L[0] * a.L[2]])

    cases = [("cubic box", "cubic", None, 0.0), ("Kelvin box", "kelvin", None, 0.0)]
    cases += [(f"Kelvin Sinai B={B:g}", "kelvin", obst, B) for B in a.B]
    cases += [(f"Kelvin box B={a.B[-1]:g}", "kelvin", None, a.B[-1])]
    print(
        "reference <r>: Poisson 0.386, GOE 0.531, GUE 0.600 (Atas et al. 2013); spacing var: Poisson 1, GOE 0.286, GUE 0.180"
    )
    res = {}
    for name, lat, ob, B in cases:
        p = sites(a.L, lat, ob)
        E = np.linalg.eigvalsh(hamiltonian(p, lat, B * bdir))
        lo, hi = int(a.window[0] * len(E)), int(a.window[1] * len(E))
        Ew = E[lo:hi]
        u = unfold(Ew)
        s = np.diff(u)
        r = ratios(Ew)
        res[name] = (s, r)
        print(
            f"{name:22s} sites {len(p):5d} levels {len(Ew):5d}  flux quanta ~{B * area / (2 * np.pi):5.2f}  <r> {r.mean():.3f}  "
            f"var s {s.var():.3f}  P(s<0.1) {np.mean(s < 0.1):.4f}  degenerate {np.mean(np.diff(Ew) < 1e-9):.3f}  [{time.time() - t0:.0f}s]",
            flush=True,
        )

    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    x = np.linspace(0, 3.5, 300)
    show = ["Kelvin box", "Kelvin Sinai B=0", f"Kelvin Sinai B={a.B[-1]:g}"]
    for k, c in zip(show, ("C7", "C2", "C3")):
        ax[0].hist(
            res[k][0],
            bins=45,
            range=(0, 3.5),
            density=True,
            histtype="step",
            lw=1.6,
            color=c,
            label=k,
        )
    ax[0].plot(x, np.exp(-x), "C7--", lw=1, label="Poisson")
    ax[0].plot(x, np.pi / 2 * x * np.exp(-np.pi * x**2 / 4), "C2--", lw=1, label="GOE")
    ax[0].plot(
        x, 32 / np.pi**2 * x**2 * np.exp(-4 * x**2 / np.pi), "C3--", lw=1, label="GUE"
    )
    ax[0].set_xlabel("unfolded spacing s")
    ax[0].set_title("spacings: box, chaotic cavity, + field")
    ax[0].legend(fontsize=8)
    xs = np.logspace(-2, 0, 100)
    for k, c in zip(show, ("C7", "C2", "C3")):
        sp = np.sort(res[k][0])
        ax[1].plot(sp, np.arange(1, len(sp) + 1) / len(sp), color=c, label=k)
    ax[1].plot(xs, 1 - np.exp(-xs), "C7:", label="Poisson")
    ax[1].plot(xs, 1 - np.exp(-np.pi * xs**2 / 4), "C2:", label="GOE")
    ax[1].plot(xs, 32 / (3 * np.pi**2) * xs**3, "C3:", label=r"GUE $\propto s^3$")
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_ylim(1e-4, 1)
    ax[1].set_xlabel("s")
    ax[1].set_title("P(spacing < s)")
    ax[1].legend(fontsize=8)
    Bs = [B * area / (2 * np.pi) for B in a.B]
    rs = [res[f"Kelvin Sinai B={B:g}"][1].mean() for B in a.B]
    ax[2].plot(np.maximum(Bs, 1e-2), rs, "o-", color="C3", label="Kelvin Sinai cavity")
    for v, lab, c in (
        (0.386, "Poisson", "C7"),
        (0.531, "GOE", "C2"),
        (0.600, "GUE", "C3"),
    ):
        ax[2].axhline(v, color=c, ls="--", lw=1, label=lab)
    ax[2].set_xscale("log")
    ax[2].set_xlabel("flux quanta through the cavity (B = 0 plotted at 0.01)")
    ax[2].set_ylabel("<r>  (ratio of consecutive spacings, no unfolding)")
    ax[2].set_title("GOE -> GUE with a uniform field")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "cavity.png", dpi=110)
    print(f"saved cavity.png [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
