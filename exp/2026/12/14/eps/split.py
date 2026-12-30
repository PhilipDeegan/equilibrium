import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "12/07/receiver"))
from bloch import HEX, bloch, cells


def speeds(plaqs, eps, inv_mu, u, kk=0.02):
    u = np.array(u, float) / np.linalg.norm(u)
    C = bloch(kk * u / 2, plaqs)
    M = C.conj().T @ np.diag(inv_mu) @ C
    w2 = np.sort(np.linalg.eigvals(np.diag(1 / eps) @ M).real)
    w = np.sqrt(np.maximum(w2, 0))
    return w[w > 1e-6][:2] / kk


def area(p):
    a, b, c, d = p
    pts = [
        np.zeros(3),
        HEX[a] / 2,
        (HEX[a] - HEX[b]) / 2,
        (HEX[a] - HEX[b] + HEX[c]) / 2,
    ]
    return 0.5 * sum(np.cross(pts[i], pts[(i + 1) % 4]) for i in range(4))


plaqs = cells()
A = np.array([area(p) for p in plaqs])
L = np.array(HEX, float) / 2
print(f"per even site (= one cell volume): {len(L)} bonds, {len(plaqs)} plaquettes")
TB = L.T @ L
TP = A.T @ A
print(
    f"bond tensor  sum l l^T = diag {np.diag(TB)} (off-diagonal max {np.abs(TB - np.diag(np.diag(TB))).max():.1e}); |l|^2 = {L[0] @ L[0]}"
)
print(
    f"plaquette tensor sum A A^T = diag {np.diag(TP)} (off-diagonal max {np.abs(TP - np.diag(np.diag(TP))).max():.1e}); |A|^2 per plaquette {sorted(set(np.round((A * A).sum(1), 4)))}"
)
print(
    f"prediction c^2 = (plaquette area count / 3) / (bond length count / 3) = {TP[0, 0]:.3f} / {TB[0, 0]:.3f} = {TP[0, 0] / TB[0, 0]:.4f}  (sqrt {np.sqrt(TP[0, 0] / TB[0, 0]):.4f})"
)
print(
    "\nmeasured (k -> 0, two transverse modes), uniform per-element capacity eps and inertia mu:"
)
for eps, mu in ((1, 1), (2, 1), (1, 3), (0.5, 0.5)):
    for d in ((1, 0, 0), (1, 1, 1)):
        s = speeds(plaqs, np.full(8, eps), np.full(len(plaqs), 1 / mu), d)
        print(
            f"  eps {eps:3} mu {mu:3} along {d}: c = {s.round(4)}  c^2 eps mu = {(s ** 2 * eps * mu).round(4)}"
        )
print(
    "\nnon-uniform: inertia split between plaquette classes (by |A|^2), prediction from the weighted tensor:"
)
cls = np.round((A * A).sum(1), 4)
for wlo, whi in ((1, 2), (2, 1), (1, 0.01)):
    im = np.where(cls == cls.min(), wlo, whi)
    T = (A * im[:, None]).T @ A
    pred = np.sqrt(np.linalg.eigvalsh(T) / TB[0, 0])
    for d in ((1, 0, 0), (1, 1, 0), (1, 1, 1)):
        s = speeds(plaqs, np.ones(8), im, d)
        print(
            f"  1/mu small-area {wlo}, large-area {whi}, along {d}: c = {s.round(4)}  (tensor predicts {pred.round(4)})"
        )
