import numpy as np

from bloch import bloch
from bops import PLAQ, prolong_k


def modes(kcell):
    Ck = bloch(kcell / 2, PLAQ)
    w2, V = np.linalg.eigh(Ck.conj().T @ Ck)
    o = np.argsort(w2)
    return w2[o], V[:, o]


def supercell(u, kf, i):
    return (np.exp(1j * (i @ kf))[:, None] * u[None, :]).ravel()


print(
    "prolongation per coarse Bloch k (exact for periodic boxes: any coarse state = sum over k): smoothest fine E with "
    "R E = E_c and no fine charge; fine field decomposed into fine branches at the same physical k (all 27 aliases)"
)
for lam, d in (
    (16, (1, 0, 0)),
    (8, (1, 0, 0)),
    (4, (1, 0, 0)),
    (8, (1, 1, 0)),
    (8, (1, 1, 1)),
    (2.5, (1, 0, 0)),
):
    dirv = np.array(d, float) / np.linalg.norm(d)
    kc = 2 * np.pi / lam * dirv
    w2c, Vc = modes(kc)
    for b, name in ((2, "photon"), (4, "flat")):
        ec = Vc[:, b]
        pe, R, Cf, Gf, i = prolong_k(kc, ec)
        w2f, Vf = modes(kc / 3)
        fine_ph = [supercell(Vf[:, p], kc / 3, i) for p in (2, 3)]
        fine_fl = [supercell(Vf[:, p], kc / 3, i) for p in range(4, 8)]
        tot = np.vdot(pe, pe).real
        ph = sum(abs(np.vdot(s, pe)) ** 2 / np.vdot(s, s).real for s in fine_ph) / tot
        fl = sum(abs(np.vdot(s, pe)) ** 2 / np.vdot(s, s).real for s in fine_fl) / tot
        wf = np.vdot(pe, Cf.conj().T @ Cf @ pe).real / tot
        print(
            f"  lambda {lam:4} coarse cells {d}: coarse {name:6} (omega^2 {w2c[b]:.4f} per coarse tick^2) -> fine: "
            f"{ph:.6f} fine photon at same k, {fl:.2e} fine flat, rest {1 - ph - fl:.2e} (aliases); "
            f"fine omega^2 {wf:.4f}/fine tick^2 = {9 * wf:.4f}/coarse; round trip {np.linalg.norm(R @ pe - ec):.1e}, "
            f"charge {np.abs(Gf.conj().T @ pe).max():.1e}",
            flush=True,
        )
