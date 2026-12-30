import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
OFFS = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
AXES = np.eye(3, dtype=int)


def kelvin_edges(n):
    """BCC (Kelvin) periodic n^3: corner c -> index c, body c (at c + 1/2) -> n^3 + c; 14 neighbours each:
    6 same-sublattice along the axes, 8 across (the body's cube corners)"""
    g = np.indices((n, n, n)).reshape(3, -1).T
    idx = lambda p: np.ravel_multi_index(((p % n).T), (n, n, n))  # noqa: E731
    V = n**3
    e = []
    for a in AXES:
        e.append(np.stack([idx(g), idx(g + a)], 1))
        e.append(np.stack([V + idx(g), V + idx(g + a)], 1))
    for o in OFFS:
        e.append(np.stack([V + idx(g), idx(g + o)], 1))
    return 2 * V, np.concatenate(e)


def cubic_edges(n):
    g = np.indices((n, n, n)).reshape(3, -1).T
    idx = lambda p: np.ravel_multi_index(((p % n).T), (n, n, n))  # noqa: E731
    return n**3, np.concatenate([np.stack([idx(g), idx(g + a)], 1) for a in AXES])


def check_simple(V, E):
    key = np.sort(E, 1)
    assert (key[:, 0] != key[:, 1]).all(), "loop"
    assert len(np.unique(key, axis=0)) == len(E), "multi-edge"
    d = np.bincount(E.ravel(), minlength=V)
    assert (d == d[0]).all(), "not regular"
    return int(d[0])


def rewire(E, swaps, rng):
    """degree-preserving double-edge swaps (a-b, c-d) -> (a-d, c-b), rejecting loops / multi-edges"""
    E = E.copy()
    have = {tuple(sorted(x)) for x in E.tolist()}
    done, tries = 0, 0
    while done < swaps:
        tries += 1
        i, j = rng.integers(len(E), size=2)
        a, b = E[i]
        c, d = E[j] if rng.random() < 0.5 else E[j][::-1]
        if len({a, b, c, d}) < 4:
            continue
        n1, n2 = tuple(sorted((a, d))), tuple(sorted((c, b)))
        if n1 in have or n2 in have:
            continue
        have -= {tuple(sorted((a, b))), tuple(sorted((c, d)))}
        have |= {n1, n2}
        E[i], E[j] = (a, d), (c, b)
        done += 1
    return E


def adjacency(V, E, phase=None):
    A = np.zeros((V, V), complex if phase is not None else float)
    w = np.ones(len(E)) if phase is None else np.exp(1j * phase)
    A[E[:, 0], E[:, 1]] = w
    A[E[:, 1], E[:, 0]] = np.conj(w)
    return A


def hashimoto_traces(V, E, Lmax):
    """tr(B^L) by brute force: B on directed edges, (u->v) -> (v->w), w != u (non-backtracking)"""
    D = np.concatenate([E, E[:, ::-1]])
    m2 = len(D)
    out_of = [[] for _ in range(V)]
    for k, (u, _) in enumerate(D):
        out_of[u].append(k)
    B = np.zeros((m2, m2))
    for k, (u, v) in enumerate(D):
        for k2 in out_of[v]:
            if D[k2][1] != u:
                B[k, k2] = 1
    P, tr = np.eye(m2), []
    for _ in range(Lmax):
        P = P @ B
        tr.append(np.trace(P))
    return np.array(tr)


def traces_from_spectrum(lam, d, V, m, Lmax):
    """Ihara-Bass: B's eigenvalues are the roots of x^2 - lam x + q (each lam) plus +-1, m - V times each"""
    q = d - 1
    r = np.sqrt((lam.astype(complex)) ** 2 - 4 * q)
    al, be = (lam + r) / 2, (lam - r) / 2
    L = np.arange(1, Lmax + 1)[:, None]
    return np.real((al**L + be**L).sum(1)) + (m - V) * (1 + (-1.0) ** L[:, 0])


def mobius(n):
    res, p, k = 1, 2, n
    while p * p <= k:
        if k % p == 0:
            k //= p
            if k % p == 0:
                return 0
            res = -res
        p += 1
    return -res if k > 1 else res


def primes_from_traces(N):
    return np.array(
        [
            sum(mobius(L // k) * N[k - 1] for k in range(1, L + 1) if L % k == 0) / L
            for L in range(1, len(N) + 1)
        ]
    )


def local_spacings(lam, win=20, keep=0.8):
    lam = np.sort(lam)
    n = len(lam)
    lo, hi = int(n * (1 - keep) / 2), int(n * (1 + keep) / 2)
    s = []
    for i in range(lo, hi - 1):
        a, b = max(0, i - win), min(n - 1, i + win)
        mean = (lam[b] - lam[a]) / (b - a)
        s.append((lam[i + 1] - lam[i]) / mean if mean > 0 else 0.0)
    return np.array(s)


def kesten_mckay(x, d):
    q = d - 1
    y = np.zeros_like(x)
    m = np.abs(x) < 2 * np.sqrt(q)
    y[m] = d * np.sqrt(4 * q - x[m] ** 2) / (2 * np.pi * (d * d - x[m] ** 2))
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--n", type=int, default=12, help="Kelvin cells per side (2 n^3 sites)"
    )
    ap.add_argument("--n-cubic", type=int, default=15)
    ap.add_argument("--Lmax", type=int, default=16)
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    log = lambda s: print(f"{s}  [{time.time() - t0:.0f}s]", flush=True)  # noqa: E731

    # check Ihara-Bass on a small Kelvin graph against brute-force non-backtracking walks
    V3, E3 = kelvin_edges(3)
    d3 = check_simple(V3, E3)
    brute = hashimoto_traces(V3, E3, 8)
    spec = traces_from_spectrum(
        np.linalg.eigvalsh(adjacency(V3, E3)), d3, V3, len(E3), 8
    )
    log(
        f"Ihara-Bass check, Kelvin n=3 (V={V3}, d={d3}): tr(B^L) brute {brute[:6].astype(int)} | spectrum "
        f"{np.round(spec[:6]).astype(int)} | max rel diff {np.max(np.abs(brute - spec) / np.maximum(brute, 1)):.1e}"
    )
    log(
        f"  prime cycles L=1..8 (n=3): {np.round(primes_from_traces(brute)).astype(int)}"
    )

    V, E = kelvin_edges(a.n)
    d = check_simple(V, E)
    m = len(E)
    Vc, Ec = cubic_edges(a.n_cubic)
    dc = check_simple(Vc, Ec)
    graphs = {
        "cubic": (Vc, Ec, dc),
        "Kelvin": (V, E, d),
        "Kelvin, 1% rewired": (V, rewire(E, m // 100, rng), d),
        "Kelvin, 10% rewired": (V, rewire(E, m // 10, rng), d),
        "random 14-regular": (V, rewire(E, 5 * m, rng), d),
    }
    log(f"graphs built: Kelvin V={V} m={m}; cubic V={Vc}")
    res = {}
    for k, (Vg, Eg, dg) in graphs.items():
        check_simple(Vg, Eg)
        lam = np.linalg.eigvalsh(adjacency(Vg, Eg))
        q = dg - 1
        triv = np.isclose(np.abs(lam), dg, atol=1e-8)
        nt = lam[~triv]
        res[k] = dict(lam=lam, d=dg, V=Vg, m=len(Eg), nt=nt)
        s = local_spacings(lam)
        log(
            f"{k:22s} d={dg:2d} 2sqrt(q)={2 * np.sqrt(q):.3f}  max|lam| non-trivial {np.max(np.abs(nt)):.3f}  "
            f"outside Ramanujan {np.mean(np.abs(nt) > 2 * np.sqrt(q) + 1e-9):.3f}  bipartite {np.isclose(lam.min(), -dg)}  "
            f"spacings: var {s.var():.3f}, degenerate (s<1e-6) {np.mean(s < 1e-6):.3f}"
        )

    # random magnetic phases on the Kelvin edges: Hermitian, not real symmetric (time reversal broken)
    for frac in (0.05, 1.0):
        lam = np.linalg.eigvalsh(
            adjacency(V, E, phase=rng.uniform(-np.pi, np.pi, m) * frac)
        )
        s = local_spacings(lam)
        res[f"Kelvin, random flux {frac:g}"] = dict(lam=lam, d=d, V=V, m=m, nt=lam)
        log(
            f"Kelvin, random flux {frac:4g}   spacings: var {s.var():.3f}, degenerate {np.mean(s < 1e-6):.3f}"
        )
    log("reference spacing var: GOE 0.273 (surmise; 0.286 exact), GUE 0.178, Poisson 1")

    # prime cycle counts from the spectrum
    print(f"\nprime cycles pi_L vs q^L / L (graph prime number theorem)")
    print(f"{'L':>3s} " + " ".join(f"{k[:18]:>20s}" for k in graphs))
    prim = {}
    for k in graphs:
        r = res[k]
        prim[k] = primes_from_traces(
            traces_from_spectrum(r["lam"], r["d"], r["V"], r["m"], a.Lmax)
        )
    for L in range(1, a.Lmax + 1):
        print(
            f"{L:3d} "
            + " ".join(
                f"{prim[k][L - 1] / ((res[k]['d'] - 1) ** L / L):20.4f}" for k in graphs
            )
        )

    fig, ax = plt.subplots(2, 3, figsize=(17, 10))
    for k, c in zip(
        ("cubic", "Kelvin", "Kelvin, 10% rewired", "random 14-regular"),
        ("C7", "C0", "C1", "C3"),
    ):
        r = res[k]
        q = r["d"] - 1
        lam = r["nt"]
        rt = np.sqrt(lam.astype(complex) ** 2 - 4 * q)
        u = np.concatenate([(lam + rt) / (2 * q), (lam - rt) / (2 * q)]) * np.sqrt(q)
        ax[0, 0].plot(u.real, u.imag, ".", ms=2, color=c, label=k, alpha=0.6)
    th = np.linspace(0, 2 * np.pi, 400)
    ax[0, 0].plot(
        np.cos(th), np.sin(th), "k", lw=0.8, label="|u| = 1/sqrt(q)  (graph RH)"
    )
    ax[0, 0].set_aspect("equal")
    ax[0, 0].set_title("Ihara zeta poles u * sqrt(q)")
    ax[0, 0].legend(fontsize=7, markerscale=4)
    x = np.linspace(-14, 14, 800)
    for k, c in zip(
        ("Kelvin", "Kelvin, 10% rewired", "random 14-regular"), ("C0", "C1", "C3")
    ):
        ax[0, 1].hist(
            res[k]["lam"],
            bins=120,
            range=(-14, 14),
            density=True,
            histtype="step",
            color=c,
            label=k,
        )
    ax[0, 1].plot(
        x, kesten_mckay(x, 14), "k", lw=1, label="Kesten-McKay (tree, d = 14)"
    )
    for sgn in (-1, 1):
        ax[0, 1].axvline(sgn * 2 * np.sqrt(13), color="k", ls=":", lw=0.8)
    ax[0, 1].set_title("adjacency spectrum (dotted: +-2 sqrt(13))")
    ax[0, 1].legend(fontsize=7)
    Ls = np.arange(1, a.Lmax + 1)
    for k, c in zip(graphs, ("C7", "C0", "C5", "C1", "C3")):
        q = res[k]["d"] - 1
        y = prim[k] / (q**Ls / Ls)
        ok = y > 1e-3
        ax[0, 2].plot(Ls[ok], y[ok], "o-", ms=3, color=c, label=k)
    ax[0, 2].axhline(1, color="k", lw=0.8)
    ax[0, 2].set_yscale("log")
    ax[0, 2].set_xlabel("cycle length L")
    ax[0, 2].set_title("prime cycles / (q^L / L)")
    ax[0, 2].legend(fontsize=7)
    s = np.linspace(0, 3.5, 300)
    for j, (keys, title) in enumerate(
        (
            (
                (
                    "Kelvin",
                    "Kelvin, 1% rewired",
                    "Kelvin, 10% rewired",
                    "random 14-regular",
                ),
                "rewiring (real symmetric)",
            ),
            (
                ("Kelvin", "Kelvin, random flux 0.05", "Kelvin, random flux 1"),
                "random flux (time reversal broken)",
            ),
        )
    ):
        axx = ax[1, j]
        for k, c in zip(keys, ("C0", "C5", "C1", "C3")):
            axx.hist(
                local_spacings(res[k]["lam"]),
                bins=50,
                range=(0, 3.5),
                density=True,
                histtype="step",
                lw=1.4,
                color=c,
                label=k,
            )
        axx.plot(s, np.exp(-s), "C7--", lw=1, label="Poisson")
        axx.plot(s, np.pi / 2 * s * np.exp(-np.pi * s**2 / 4), "k--", lw=1, label="GOE")
        axx.plot(
            s,
            32 / np.pi**2 * s**2 * np.exp(-4 * s**2 / np.pi),
            "k:",
            lw=1.2,
            label="GUE",
        )
        axx.set_ylim(0, 1.3)
        axx.set_xlabel("unfolded spacing s")
        axx.set_title(title)
        axx.legend(fontsize=7)
    ax[1, 2].axis("off")
    fig.tight_layout()
    fig.savefig(HERE / "ihara.png", dpi=110)
    log("saved ihara.png")


if __name__ == "__main__":
    main()
