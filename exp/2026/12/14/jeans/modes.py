import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "12/07/receiver"))
from big_antenna import build
from bloch import HEX, bloch, cells

C_LAT = np.sqrt(1.5)


def cavity(L):
    n = max(L) + 4
    C, r = build(n)
    c = r / 2
    H = np.array(HEX, float) / 2
    ev = np.repeat(c, 8, axis=0)
    od = ev + np.tile(H, (n**3, 1))
    lo, hi = 2.0, 2.0 + np.array(L, float) - 1
    keep = np.all((ev >= lo) & (ev <= hi) & (od >= lo) & (od <= hi), axis=1)
    Ck = C[:, keep]
    Ck = Ck[np.asarray(abs(Ck).sum(1)).ravel() > 0]
    return Ck, keep.sum(), np.prod(np.array(L, float) - 1)


def bulk_counts(ws, nk=40):
    plaqs = cells()
    g = 2 * np.pi * (np.arange(nk) + 0.5) / nk - np.pi
    allw = []
    for kx in g:
        for ky in g:
            for kz in g:
                B = bloch(np.array([kx, ky, kz]) / 2, plaqs)
                allw.append(np.sqrt(np.maximum(np.linalg.eigvalsh(B.conj().T @ B), 0)))
    allw = np.sort(np.concatenate(allw))
    return np.array([(allw[allw > 1e-6] <= w).sum() for w in ws]) / nk**3, allw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", default="9,10,11")
    a = ap.parse_args()
    L = [int(x) for x in a.L.split(",")]
    t0 = time.time()
    C, nb, V = cavity(L)
    K = (C.T @ C).toarray()
    w = np.sqrt(np.maximum(np.linalg.eigvalsh(K), 0))
    nz = (w < 1e-6).sum()
    w = w[w > 1e-6]
    ws = np.array([0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 4.8, 4.9, 5.0])
    nb_cell, allw = bulk_counts(ws)
    print(
        f"closed conductor cavity {L} cells (interior volume {V:.0f}), {nb} bonds, {C.shape[0]} loops; {len(w)} oscillating modes, "
        f"{nz} static; band top {w.max():.3f} (bulk top {allw.max():.3f}) | {time.time() - t0:.0f}s"
    )
    print(
        "  omega | modes <= omega | V x bulk lattice count | continuum Weyl V w^3/(3 pi^2 c^3) | box - V bulk"
    )
    for x, b in zip(ws, nb_cell):
        nbox = (w <= x).sum()
        weyl = V * x**3 / (3 * np.pi**2 * C_LAT**3)
        print(
            f"  {x:4.2f} | {nbox:7d} | {V * b:9.1f} | {weyl:9.1f} | {nbox - V * b:+8.1f}"
        )


if __name__ == "__main__":
    main()
