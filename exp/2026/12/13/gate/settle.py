import argparse
import time

import numpy as np

from swap import Swap, fill_stores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--E", type=float, default=3.0)
    ap.add_argument("--shape", default="slab")
    ap.add_argument("--w", type=float, default=4.0)
    ap.add_argument("--settle", type=int, default=4000)
    ap.add_argument("--avg", type=int, default=8000)
    ap.add_argument("--far", type=float, default=13.0)
    ap.add_argument("--dmax", type=float, default=17.0)
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    n, c = a.n, a.n / 2
    P = [
        np.indices((n,) * 3).transpose(1, 2, 3, 0).astype(float) + h for h in (0.0, 0.5)
    ]
    X = [((p - c) + n / 2) % n - n / 2 for p in P]
    if a.shape == "slab":
        dist = [np.abs(x[..., 0]) - a.w / 2 for x in X]
    elif a.shape == "ball":
        dist = [np.linalg.norm(x, axis=-1) - a.w / 2 for x in X]
    else:
        dist = [np.full((n,) * 3, 99.0) for _ in X]
    s = [(d < 0).astype(int) for d in dist]
    g = Swap(s, [np.zeros((n,) * 3), np.zeros((n,) * 3)])
    g.pool = True
    rest = int(a.E * 2 * n**3) - g.bonds()
    rest -= rest % 2
    g.d = fill_stores(n, rest, 10**9, np.random.default_rng(a.seed))
    T0 = g.total()
    t0 = time.time()
    for _ in range(a.settle):
        g.step()
    acc = [np.zeros((n,) * 3), np.zeros((n,) * 3)]
    mac = [np.zeros((n,) * 3), np.zeros((n,) * 3)]
    eac = [np.zeros((n,) * 3), np.zeros((n,) * 3)]
    eh = [[np.zeros((n,) * 3), np.zeros((n,) * 3)] for _ in (0, 1)]
    sw = tp = 0
    for t in range(a.avg):
        r = g.step()
        sw, tp = sw + r[0], tp + r[1]
        if t % 4 == 0:
            for k in (0, 1):
                acc[k] += g.d[k]
                mac[k] += g.s[k]
                e = g.d[k] + (8 - g.alike(k)) / 2
                eac[k] += e
                eh[int(t >= a.avg // 2)][k] += e
    m = a.avg // 4
    st = [x / m for x in acc]
    mi = [x / m for x in mac]
    en = [x / m for x in eac]
    print(
        f"settle: swap --pool, n {n}, E {a.E}, {a.shape} of minority, width {a.w}, settle {a.settle}, average {a.avg} | "
        f"swaps/site/tick {sw / a.avg / n**3:.4f}, releases {tp / a.avg / n**3:.4f}, conserved {g.total() == T0} | {time.time() - t0:.0f}s"
    )
    D = np.concatenate([d.ravel() for d in dist])
    S = np.concatenate([x.ravel() for x in st])
    M = np.concatenate([x.ravel() for x in mi])
    En = np.concatenate([x.ravel() for x in en])
    farsel = D > a.far
    far, efar = S[farsel].mean(), En[farsel].mean()
    print(
        f"  far (d > {a.far}) store {far:.4f}, total energy per site {efar:.4f}; by distance from the surface (outside > 0): store - far, total energy - far, minority"
    )
    for lo in np.arange(-a.w / 2, min(D.max(), a.dmax), 1.0):
        sel = (D >= lo) & (D < lo + 1)
        if sel.any():
            print(
                f"    d {lo:+5.1f}..{lo + 1:+5.1f}: store {S[sel].mean() - far:+.4f}  energy {En[sel].mean() - efar:+.4f}  minority {M[sel].mean():.4f}  ({sel.sum()} sites)"
            )
    for hh in (0, 1):
        Eh = np.concatenate([x.ravel() for x in eh[hh]]) / (m / 2)
        row = []
        for lo in np.arange(0.0, min(D.max(), a.dmax), 1.0):
            sel = (D >= lo) & (D < lo + 1)
            row.append(f"{Eh[sel].mean() - Eh[farsel].mean():+.3f}")
        print(f"  half {hh + 1} energy - far, d 0,1,2..: " + " ".join(row))
    if a.shape == "ball":
        Xa = np.concatenate([x.reshape(-1, 3) for x in X])
        U = Xa / np.maximum(np.linalg.norm(Xa, axis=1), 1e-9)[:, None]
        fam = {
            "100": np.eye(3),
            "110": np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1]]) / np.sqrt(2),
            "111": np.array([[1, 1, 1]]) / np.sqrt(3),
        }
        for nm, vs in fam.items():
            cone = np.max(np.abs(U @ vs.T), 1) > 0.95
            row = []
            for lo in (0.0, 2.0, 4.0, 6.0):
                sel = cone & (D >= lo) & (D < lo + 2)
                row.append(f"{S[sel].mean() - far:+.4f}" if sel.any() else "  n/a ")
            print(f"  [{nm}] store - far at d 0-2, 2-4, 4-6, 6-8: " + " ".join(row))


if __name__ == "__main__":
    main()
