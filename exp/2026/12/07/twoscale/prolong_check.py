import time

import numpy as np

from bloch import bloch, cells
from ops import lattice, prolongation

PLAQ = cells()
nc = 8
t0 = time.time()
P, R, S = prolongation(nc)
Cf, Gf, i_f = lattice(3 * nc)
Cc, Gc, i_c = lattice(nc)
print(
    f"prolongation coarse {nc}^3 -> fine {3 * nc}^3: smoothest fine E (min |C E|^2 + |G^T E|^2) with R E = E_c and "
    f"fine Gauss fixed; factorised in {time.time() - t0:.0f}s",
    flush=True,
)
e = np.random.randn(R.shape[0])
e -= Gc @ np.linalg.lstsq(Gc.toarray(), e, rcond=None)[0]
pe = P(e)
print(
    f"  random div-free coarse E: round trip |R P e - e| / |e| = {np.linalg.norm(R @ pe - e) / np.linalg.norm(e):.1e}; "
    f"fine charge created max |G_f^T P e| = {np.abs(Gf.T @ pe).max():.1e}",
    flush=True,
)


def mode(i, kcell, pol):
    Ck = bloch(kcell / 2, PLAQ)
    w2, V = np.linalg.eigh(Ck.conj().T @ Ck)
    u = V[:, np.argsort(w2)[pol]]
    return (
        np.exp(1j * (2 * i.astype(float) @ (kcell / 2)))[:, None] * u[None, :]
    ).ravel()


for m, d in (
    (1, (1, 0, 0)),
    (2, (1, 0, 0)),
    (1, (1, 1, 0)),
    (2, (1, 1, 1)),
    (4, (1, 0, 0)),
):
    kc = 2 * np.pi / nc * m * np.array(d, float)
    lam = nc / (m * np.linalg.norm(d))
    for pol in (2, 3):
        ec = mode(i_c, kc, pol)
        pe = P(ec)
        sub = [mode(i_f, kc / 3, p) for p in (2, 3)]
        ov = (
            sum(abs(np.vdot(s, pe)) ** 2 / np.vdot(s, s).real for s in sub)
            / np.vdot(pe, pe).real
        )
        print(
            f"  coarse photon lambda {lam:5.2f} along {d} pol {pol - 1}: P(e) in fine photon subspace at same k: "
            f"{ov:.6f} (leak {1 - ov:.1e}); round trip {np.linalg.norm(R @ pe - ec) / np.linalg.norm(ec):.1e}",
            flush=True,
        )
