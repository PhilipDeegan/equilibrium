import argparse
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigs


def shift(Nu, Nv, du, dv):
    i = np.arange(Nu * Nv)
    u, v = i // Nv, i % Nv
    j = ((u - du) % Nu) * Nv + (v - dv) % Nv
    return sp.csr_matrix((np.ones(len(i)), (i, j)), shape=(len(i),) * 2)


def half(th, Sp, Sm):
    c, s = sp.diags(np.cos(th).ravel()), sp.diags(1j * np.sin(th).ravel())
    return sp.bmat([[c @ Sp, s @ Sm], [s @ Sp, c @ Sm]]).tocsc()


def grads(z):
    tu = np.abs(np.roll(z, -1, 0) - np.roll(z, 1, 0)) / 4
    tv = np.abs(np.roll(z, -1, 1) - np.roll(z, 1, 1)) / 4
    return tu, tv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Nv", type=int, default=32)
    ap.add_argument("--aspect", type=float, default=2.0)
    ap.add_argument("--amp", type=float, default=0.5)
    ap.add_argument("--geom", type=int, default=1)
    ap.add_argument("--pq", default="1,1;2,1;1,2;3,1;2,3;3,2;4,1;1,3;4,3;5,2")
    ap.add_argument("--it", type=int, default=30)
    ap.add_argument("--mix", type=float, default=0.3)
    ap.add_argument("--width", type=float, default=0.0)
    a = ap.parse_args()
    t0 = time.time()
    Nv = a.Nv
    Nu = int(round(a.aspect * Nv))
    M = Nu * Nv
    v = 2 * np.pi * np.arange(Nv) / Nv
    zg = np.log((a.aspect + np.cos(v)) / a.aspect)[None, :] * np.ones((Nu, 1)) * a.geom
    SpU, SmU, SpV, SmV = (
        shift(Nu, Nv, 1, 0),
        shift(Nu, Nv, -1, 0),
        shift(Nu, Nv, 0, 1),
        shift(Nu, Nv, 0, -1),
    )
    uu, vv = np.meshgrid(np.arange(Nu), np.arange(Nv), indexing="ij")
    print(
        f"torus: {Nu} x {Nv} cells (toroidal x poloidal, aspect R/a {a.aspect}), 2D split-step L/R walk (half-step along u, then v; "
        f"coin theta = |d zeta| / 2 per direction); zeta = geometry ln((R + a cos v)/R) [{a.geom}] + self term -amp x M x Re(L* R) / norm "
        f"(amp {a.amp}, scaled per cell so it is resolution-free; response width {a.width} of the poloidal circumference); seeds (p turns toroidal, q poloidal)",
        flush=True,
    )
    for pq in a.pq.split(";"):
        p, q = map(int, pq.split(","))
        ph = 2 * np.pi * (p * uu / Nu + q * vv / Nv)
        psi = np.concatenate([np.exp(1j * ph).ravel(), np.exp(-1j * ph).ravel()])
        psi /= np.linalg.norm(psi)
        zs = np.zeros((Nu, Nv))
        om = None
        for it in range(a.it + 1):
            src = (
                np.real(np.conj(psi[:M]) * psi[M:]).reshape(Nu, Nv)
                / (abs(psi) ** 2).sum()
            )
            if a.width > 0:
                ku = np.fft.fftfreq(Nu)[:, None]
                kv = np.fft.fftfreq(Nv)[None, :]
                sw = a.width * Nv
                src = np.real(
                    np.fft.ifft2(
                        np.fft.fft2(src)
                        * np.exp(-0.5 * (2 * np.pi * sw) ** 2 * (ku**2 + kv**2))
                    )
                )
            zs = (1 - a.mix) * zs + a.mix * (-a.amp * M * src)
            z = zg + zs
            tu, tv = grads(z)
            U = (half(tv, SpV, SmV) @ half(tu, SpU, SmU)).tocsc()
            if om is None:
                om = np.angle(np.vdot(psi, U @ psi))
            w, V = eigs(U, k=6, sigma=np.exp(1j * om), which="LM", tol=1e-10)
            ov = np.abs(V.conj().T @ psi)
            j = np.argmax(ov)
            new = V[:, j] / np.linalg.norm(V[:, j])
            om = np.angle(w[j])
            psi = new
        rho = abs(psi[:M]) ** 2 + abs(psi[M:]) ** 2
        rho /= rho.sum()
        part = 1 / (rho**2).sum() / M
        size = np.exp(zs - zs.max())
        F = np.abs(np.fft.fft2(psi[:M].reshape(Nu, Nv))) ** 2
        ku, kv = np.unravel_index(np.argmax(F), F.shape)
        ku, kv = (ku + Nu // 2) % Nu - Nu // 2, (kv + Nv // 2) % Nv - Nv // 2
        dom = F.max() / F.sum()
        lay_v = size.mean(0)
        print(
            f"  (p,q) ({p},{q}) -> L mode ({ku},{kv}) share {dom:.2f}: overlap {ov[j]:.4f} | frequency x Nv {abs(om) * Nv:.3f} | occupied share {part:.3f} | self layers x"
            f"{size.min():.3f}-1, mean |grad| {np.mean(np.abs(np.diff(zs, axis=0))) + np.mean(np.abs(np.diff(zs, axis=1))):.4f} | "
            f"density outer/inner side {rho.reshape(Nu, Nv)[:, np.abs(v - np.pi) > np.pi / 2].sum() / max(rho.reshape(Nu, Nv)[:, np.abs(v - np.pi) <= np.pi / 2].sum(), 1e-12):.3f} "
            f"| {time.time() - t0:.0f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
