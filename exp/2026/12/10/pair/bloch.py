import itertools

import numpy as np

HEX = [np.array(h) for h in itertools.product((-1, 1), repeat=3)]


def cells():
    out = []
    for a, b, c in itertools.product(range(8), repeat=3):
        d = HEX[a] - HEX[b] + HEX[c]
        if (
            a == b
            or b == c
            or (d == HEX[a]).all()
            or not any((d == h).all() for h in HEX)
        ):
            continue
        out.append((a, b, c, int(next(i for i, h in enumerate(HEX) if (d == h).all()))))
    uniq = {}
    for a, b, c, d in out:
        pts = [np.zeros(3, int), HEX[a], HEX[a] - HEX[b], HEX[a] - HEX[b] + HEX[c]]
        key = tuple(sorted(tuple(p) for p in pts))
        cen = tuple(sorted(tuple(p) for p in pts))
        shifted = min(
            tuple(sorted(tuple(int(x) for x in (p - q)) for p in pts))
            for q in pts
            if (np.array(q) % 2 == 0).all()
        )
        uniq.setdefault(shifted, (a, b, c, d))
    return list(uniq.values())


def bloch(k, plaqs):
    rows = []
    for a, b, c, d in plaqs:
        r = np.zeros(8, complex)
        e1 = np.zeros(3)
        e2 = HEX[a] - HEX[b]
        r[a] += np.exp(1j * k @ e1)
        r[b] -= np.exp(1j * k @ e2)
        r[c] += np.exp(1j * k @ e2)
        r[d] -= np.exp(1j * k @ e1)
        rows.append(r)
    return np.array(rows)


if __name__ == "__main__":
    plaqs = cells()
    print(f"distinct plaquettes per even site: {len(plaqs)}", flush=True)
    for name, u in (("[100]", (1, 0, 0)), ("[110]", (1, 1, 0)), ("[111]", (1, 1, 1))):
        u = np.array(u, float) / np.linalg.norm(u)
        print(
            f"k along {name}: eigenvalues of C(k)^H C(k) (= omega^2), k in units of 1/cell (cell = 2 doubled units)",
            flush=True,
        )
        for kk in (0.05, 0.1, 0.2, 0.4, 0.8, 1.6):
            k = kk * u / 2
            w2 = np.sort(np.linalg.eigvalsh(bloch(k, plaqs).conj().T @ bloch(k, plaqs)))
            w = np.sqrt(np.maximum(w2, 0))
            print(
                f"   |k|={kk:4.2f}: omega "
                + " ".join(f"{x:6.3f}" for x in w)
                + f"   lowest nonzero omega/k {w[w > 1e-6].min() / kk if (w > 1e-6).any() else 0:.3f}",
                flush=True,
            )
