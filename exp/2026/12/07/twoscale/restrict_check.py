import numpy as np

from bloch import bloch, cells
from ops import lattice, restriction

PLAQ = cells()
nc = 8
R, S = restriction(nc)
_, _, i_f = lattice(3 * nc)
_, _, i_c = lattice(nc)


def basis(kcell):
    Ck = bloch(kcell / 2, PLAQ)
    w2, V = np.linalg.eigh(Ck.conj().T @ Ck)
    return w2, V


print(
    f"restriction R (sum of the 27 fine bond fluxes between parent blocks) of a fine photon mode, coarse {nc}^3 / "
    f"fine {3 * nc}^3; decomposed into the coarse Bloch branches at the same physical k",
    flush=True,
)
for m, direc in (
    (1, (1, 0, 0)),
    (2, (1, 0, 0)),
    (1, (1, 1, 0)),
    (2, (1, 1, 1)),
    (4, (1, 0, 0)),
):
    kc = 2 * np.pi / nc * m * np.array(direc, float)
    lam = nc / (m * np.linalg.norm(direc))
    kf = kc / 3
    w2f, Vf = basis(kf)
    w2c, Vc = basis(kc)
    for pol in (2, 3):
        u = Vf[:, np.argsort(w2f)[pol]]
        Ef = (
            np.exp(1j * (2 * i_f.astype(float) @ (kf / 2)))[:, None] * u[None, :]
        ).ravel()
        X = (R @ Ef).reshape(nc**3, 8) / np.exp(
            1j * (2 * i_c.astype(float) @ (kc / 2))
        )[:, None]
        x = X.mean(0)
        spread = np.abs(X - x).max() / np.abs(x).max()
        o = np.argsort(w2c)
        c = Vc.conj().T @ x
        tot = np.vdot(x, x).real
        static, photon, flat = (
            (np.abs(c[o[:2]]) ** 2).sum() / tot,
            (np.abs(c[o[2:4]]) ** 2).sum() / tot,
            (np.abs(c[o[4:]]) ** 2).sum() / tot,
        )
        print(
            f"  lambda {lam:5.2f} coarse cells along {direc}, pol {pol - 1}: |R E_f| / |E_f per fine bond| "
            f"{np.linalg.norm(x):.4f}; photon {photon:.6f} static {static:.1e} flat {flat:.2e}; "
            f"(Bloch-consistency {spread:.1e})",
            flush=True,
        )
