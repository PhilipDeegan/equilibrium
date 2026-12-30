import time

import numpy as np

from big_antenna import build
from bloch import bloch
from bops import PLAQ, cell_ops, cell_restriction
from ops import restriction

nc, dtc, tend = 12, 0.05, 20.0
t0 = time.time()
Cc, rc = build(nc)
Cf, rf = build(3 * nc)
CcT, CfT = Cc.T.tocsr(), Cf.T.tocsr()
R, _ = restriction(nc)
ic, if_ = rc // 2, rf // 2
Nc = nc**3
ks = (
    2
    * np.pi
    * np.stack(
        np.meshgrid(*[np.fft.fftfreq(nc) * nc / nc] * 3, indexing="ij"), -1
    ).reshape(-1, 3)
)


def prolong_map(kc):
    Cf3, Gf3, _ = cell_ops(3, kc / 3)
    R3, _, _ = cell_restriction(kc)
    A = Cf3.conj().T @ Cf3 + Gf3 @ Gf3.conj().T
    Cons = np.vstack([R3, Gf3.conj().T])
    K = np.block([[A, Cons.conj().T], [Cons, np.zeros((Cons.shape[0], Cons.shape[0]))]])
    rhs = np.zeros((K.shape[0], 8), complex)
    rhs[216:224] = np.eye(8)
    return np.linalg.lstsq(K, rhs, rcond=1e-12)[0][:216]


seed = np.zeros((nc, nc, nc, 8))
c = nc // 2
d2 = ((ic - c) ** 2).sum(1).reshape(nc, nc, nc)
rng = np.random.default_rng(1)
seed += np.exp(-d2 / (2 * 1.5**2))[..., None] * rng.standard_normal(8)
X = np.fft.fftn(seed, axes=(0, 1, 2)).reshape(-1, 8) / Nc
Y = np.zeros((Nc, 216), complex)
Xg = np.zeros_like(X)
band_w = []
for n, k in enumerate(ks):
    Ck = bloch(k / 2, PLAQ)
    w2, V = np.linalg.eigh(Ck.conj().T @ Ck)
    Vg = V[:, np.argsort(w2)[4:]]
    xg = Vg @ (Vg.conj().T @ X[n])
    Xg[n] = xg
    band_w.append(np.sqrt(np.sort(w2)[4:]))
    Y[n] = prolong_map(k) @ xg
Ec = (np.fft.ifftn(Xg.reshape(nc, nc, nc, 8), axes=(0, 1, 2)) * Nc).real.reshape(-1)
Yf = (np.fft.ifftn(Y.reshape(nc, nc, nc, 216), axes=(0, 1, 2)) * Nc).real
I, loc = if_ // 3, if_ % 3
lidx = (loc[:, 0] * 3 + loc[:, 1]) * 3 + loc[:, 2]
Ef = Yf.reshape(nc, nc, nc, 27, 8)[I[:, 0], I[:, 1], I[:, 2], lidx].reshape(-1)
bw = np.array(band_w)
print(
    f"gapped-band packet: coarse {nc}^3 / fine {3 * nc}^3, seed Gaussian width 1.5 coarse cells projected on the 4 "
    f"gapped branches (coarse omega {bw.min():.2f}..{bw.max():.2f} per coarse tick), B = 0 start; fine IC = prolongation; "
    f"setup {time.time() - t0:.0f}s",
    flush=True,
)
print(
    f"  IC: |R E_f - E_c|/|E_c| {np.linalg.norm(R @ Ef - Ec) / np.linalg.norm(Ec):.1e}; fine energy / coarse energy "
    f"(per-bond sums, x 9^2/27 scale) {np.sum(Ef**2) * 81 / 27 / np.sum(Ec**2):.2f}",
    flush=True,
)
rcb = np.repeat(ic.astype(float), 8, axis=0)
rfb = np.repeat(if_.astype(float) / 3, 8, axis=0)
inner_c = ((rcb - c) ** 2).sum(1) <= 9
inner_f = ((rfb - c) ** 2).sum(1) <= 9
Bc = np.zeros(Cc.shape[0])
Bf = np.zeros(Cf.shape[0])
E0c, E0f = Ec.copy(), Ef.copy()
for s in range(1, int(tend / dtc) + 1):
    Bc -= dtc * (Cc @ Ec)
    Ec += dtc * (CcT @ Bc)
    Bf -= 3 * dtc * (Cf @ Ef)
    Ef += 3 * dtc * (CfT @ Bf)
    t = s * dtc
    if s in (5, 10, 20, 40) or s % 80 == 0:
        mis = np.linalg.norm(R @ Ef - Ec) / np.linalg.norm(Ec)
        loc_c = (Ec[inner_c] ** 2).sum() / (Ec**2).sum()
        loc_f = (Ef[inner_f] ** 2).sum() / (Ef**2).sum()
        corr_c = (Ec @ E0c) / np.linalg.norm(E0c) ** 2
        print(
            f"  t {t:5.2f} (coarse periods ~{t * 4.8 / 6.283:5.1f}): mismatch |R E_f - E_c|/|E_c| {mis:.3f}; "
            f"energy within 3 coarse cells: coarse {loc_c:.3f}, fine {loc_f:.3f}; |R E_f|/|E_c| "
            f"{np.linalg.norm(R @ Ef) / np.linalg.norm(Ec):.3f}",
            flush=True,
        )
