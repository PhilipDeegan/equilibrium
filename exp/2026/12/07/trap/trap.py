import argparse
import time

import numpy as np

from bloch import bloch, cells
from ops import lattice

PLAQ = cells()


def packet(n, i, lam, sig, circ):
    k0 = 2 * np.pi / lam
    f = np.fft.fftfreq(n) * 2 * np.pi
    KX, KY, KZ = np.meshgrid(f, f, f, indexing="ij")
    Z = np.zeros((n, n, n, 8), complex)
    for sgn in (1, -1):
        g = np.exp(-((KX - sgn * k0) ** 2 + KY**2 + KZ**2) * sig**2 / 2)
        for idx in zip(*np.nonzero(g > 1e-5)):
            k = np.array([KX[idx], KY[idx], KZ[idx]])
            Ck = bloch(k / 2, PLAQ)
            w2, V = np.linalg.eigh(Ck.conj().T @ Ck)
            o = np.argsort(w2)
            v2, v3 = V[:, o[2]], V[:, o[3]]
            H = np.array(__import__("big_antenna").HEX, float)
            m2, m3 = H.T @ v2, H.T @ v3
            uz = m3[1] * v2 - m2[1] * v3
            uy = m3[2] * v2 - m2[2] * v3
            uz /= np.linalg.norm(H.T @ uz) + 1e-30
            uy /= np.linalg.norm(H.T @ uy) + 1e-30
            uz *= np.conj((H.T @ uz)[2]) / (abs((H.T @ uz)[2]) + 1e-30)
            uy *= np.conj((H.T @ uy)[1]) / (abs((H.T @ uy)[1]) + 1e-30)
            u = (uy + 1j * uz) / np.sqrt(2) if circ else uz
            Z[idx] += g[idx] * u
    c = n // 2
    shift = np.exp(
        -1j
        * (
            np.stack(np.meshgrid(f, f, f, indexing="ij"), -1)
            @ np.array([c, c, c], float)
        )
    )
    z = np.fft.ifftn(Z * shift[..., None], axes=(0, 1, 2))
    E = z.real.reshape(-1)
    return E / np.abs(E).max()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--lam", type=float, default=8)
    ap.add_argument("--sig", type=float, default=6)
    ap.add_argument("--R", type=float, default=8)
    ap.add_argument("--s", type=float, nargs="+", default=[0.0, 0.1, 0.25, 0.5])
    ap.add_argument("--circ", action="store_true")
    ap.add_argument("--tend", type=float, default=60)
    ap.add_argument("--dt", type=float, default=0.1)
    a = ap.parse_args()
    t0 = time.time()
    n = a.n
    C, G, i = lattice(n)
    CT = C.T.tocsr()
    N = n**3
    E0 = packet(n, i, a.lam, a.sig, a.circ)
    f = np.fft.fftfreq(n) * 2 * np.pi
    KX, KY, KZ = np.meshgrid(f, f, f, indexing="ij")
    sk = a.R / 2
    Kf = np.exp(-(KX**2 + KY**2 + KZ**2) * sk**2)
    pos = i.astype(float)
    c = n // 2
    rr = np.linalg.norm(pos - c, axis=1)
    inner = rr <= 2 * a.sig

    def phi(E):
        rho = (E.reshape(N, 8) ** 2).sum(1).reshape(n, n, n)
        return np.fft.ifftn(np.fft.fftn(rho) * Kf).real.reshape(-1)

    print(
        f"self-trapping: H = E^2/2 + B^2/2 - (kappa/4) sum rhobar^2, rhobar = E^2 smoothed (Gaussian sigma R/2, R "
        f"{a.R}); dB/dt = -C (E (1 - kappa Phi)), dE/dt = C^T B. Standing packet lambda {a.lam}, envelope sigma "
        f"{a.sig}, {'circular' if a.circ else 'linear'}, B = 0, box {n}^3; s = kappa Phi_peak(0); gauss "
        f"|G^T E0| {np.abs(G.T @ E0).max():.1e}; setup {time.time() - t0:.0f}s",
        flush=True,
    )
    phi0 = phi(E0).max()
    for s in a.s:
        kap = s / phi0
        E, B = E0.copy(), np.zeros(C.shape[0])
        rows = []
        Hs = []
        for st in range(int(a.tend / a.dt) + 1):
            if st % int(5 / a.dt) == 0:
                p = phi(E)
                e = 0.5 * (E.reshape(N, 8) ** 2).sum(1) + 0.5 * (
                    B.reshape(24, N) ** 2
                ).sum(0)
                frac = e[inner].sum() / e.sum()
                Hs.append(
                    0.5 * E @ E
                    + 0.5 * B @ B
                    - kap / 4 * np.sum(p * (E.reshape(N, 8) ** 2).sum(1))
                )
                rows.append((st * a.dt, frac, kap * p.max()))
            fac = np.repeat(1 - kap * phi(E), 8)
            B -= 0.5 * a.dt * (C @ (E * fac))
            E += a.dt * (CT @ B)
            fac = np.repeat(1 - kap * phi(E), 8)
            B -= 0.5 * a.dt * (C @ (E * fac))
        line = " ".join(f"{fr:.2f}" for _, fr, _ in rows)
        print(
            f"  s {s:4.2f}: energy (E+B) fraction within 2 sigma, every 5: {line} | max kappa Phi {max(r[2] for r in rows):.2f} "
            f"| H drift {(Hs[-1] - Hs[0]) / abs(Hs[0]):+.1e} | {time.time() - t0:.0f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
