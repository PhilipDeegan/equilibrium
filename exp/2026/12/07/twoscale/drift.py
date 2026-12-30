import time

import numpy as np

from big_antenna import build
from bloch import bloch
from bops import PLAQ, cell_ops, prolong_k
from ops import restriction

nc, dtc, periods = 16, 0.05, 20
t0 = time.time()
Cc, rc = build(nc)
Cf, rf = build(3 * nc)
CcT, CfT = Cc.T.tocsr(), Cf.T.tocsr()
R, _ = restriction(nc)
ic, if_ = rc // 2, rf // 2
print(
    f"two-scale drift: coarse {nc}^3, fine {3 * nc}^3 (ratio 3), same physical dt (coarse {dtc}, fine {3 * dtc} fine "
    f"ticks), same step count; fine IC = prolongation of the coarse IC (E and dE/dt), compare R E_fine with E_coarse; "
    f"setup {time.time() - t0:.0f}s",
    flush=True,
)
for m in (1, 2, 3):
    kc = np.array([2 * np.pi / nc * m, 0, 0])
    lam = nc / m
    Ck = bloch(kc / 2, PLAQ)
    w2, V = np.linalg.eigh(Ck.conj().T @ Ck)
    o = np.argsort(w2)
    u, wc = V[:, o[2]], np.sqrt(w2[o[2]])
    Ec_k = u
    Ed_k = -1j * wc * u
    pe, _, Cf3, _, _ = prolong_k(kc, Ec_k)
    pd, _, _, _, _ = prolong_k(kc, Ed_k)
    pd = pd / 3
    psi = np.linalg.pinv(Cf3.conj().T @ Cf3) @ pd
    pb = Cf3 @ psi
    I, loc = if_ // 3, if_ % 3
    lidx = (loc[:, 0] * 3 + loc[:, 1]) * 3 + loc[:, 2]
    ph = np.exp(1j * (I @ kc))
    Ef = (ph[:, None] * pe.reshape(27, 8)[lidx]).ravel()
    Nf = (3 * nc) ** 3
    pb27 = pb.reshape(24, 27)
    Bf = np.concatenate([ph * pb27[t][lidx] for t in range(24)])
    phc = np.exp(1j * (ic @ kc))
    Ec = (phc[:, None] * u[None, :]).ravel()
    Bc = Cc @ Ec / (1j * wc)
    print(
        f"  IC check: |R E_f - E_c| / |E_c| = {np.linalg.norm(R @ Ef - Ec) / np.linalg.norm(Ec):.1e}",
        flush=True,
    )
    Ec, Bc, Ef, Bf = Ec.real.copy(), Bc.real.copy(), Ef.real.copy(), Bf.real.copy()
    P = 2 * np.pi / wc
    steps = int(periods * P / dtc)
    wf_k = np.linalg.eigvalsh(cell_ops(1, kc / 3)[0].conj().T @ cell_ops(1, kc / 3)[0])
    wf = np.sqrt(np.sort(wf_k)[2]) * 3
    rows = []
    for s in range(1, steps + 1):
        Bc -= dtc * (Cc @ Ec)
        Ec += dtc * (CcT @ Bc)
        Bf -= 3 * dtc * (Cf @ Ef)
        Ef += 3 * dtc * (CfT @ Bf)
        if s % int(P / dtc) == 0:
            rows.append((s * dtc / P, np.linalg.norm(R @ Ef - Ec) / np.linalg.norm(Ec)))
    pred = [2 * abs(np.sin((wf - wc) * t * P / 2)) for t, _ in rows]
    print(
        f"  lambda {lam:5.2f}: omega coarse {wc:.5f}, fine (coarse units) {wf:.5f}, dw/w {(wf - wc) / wc:+.2e}; "
        f"{time.time() - t0:.0f}s",
        flush=True,
    )
    for (t, d), p in list(zip(rows, pred))[::4] + [(rows[-1], pred[-1])]:
        print(
            f"     period {t:5.1f}: |R E_f - E_c|/|E_c| {d:.3e}   (phase-drift prediction {p:.3e})",
            flush=True,
        )
