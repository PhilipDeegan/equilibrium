import argparse
import time

import numpy as np

from equilibrium.substrate.walk import AS, HS


def hop(X, mats, sign):
    out = np.zeros_like(X)
    for h, A in zip(HS.astype(int), mats):
        out += np.roll(X, tuple(-sign * h), axis=(0, 1, 2)) @ A.T
    return out


def coupling(zeta):
    g = np.zeros(zeta.shape + (3,))
    for h in HS.astype(int):
        g += (np.roll(zeta, tuple(-h), axis=(0, 1, 2)) - zeta)[..., None] * h
    g /= 8
    return np.linalg.norm(g, axis=-1) / 2


def run(L, R, theta, steps, parity=True):
    AH = AS.conj().transpose(0, 2, 1)
    c, s = np.cos(theta)[..., None], np.sin(theta)[..., None]
    for t in range(steps):
        AL, AR = (AH, AS) if parity and t % 2 else (AS, AH)
        Lh, Rh = hop(L, AL, +1), hop(R, AR, -1)
        L, R = c * Lh + 1j * s * Rh, 1j * s * Lh + c * Rh
    return L, R


def packet(shape, lam, sig, x0, ky=0.0):
    k = np.array([2 * np.pi / lam, ky, 0.0])
    W = (AS * np.exp(1j * HS @ k)[:, None, None]).sum(0)
    w, V = np.linalg.eig(W)
    x = np.arange(shape[0])[:, None, None]
    y = np.arange(shape[1])[None, :, None]
    env = np.exp(-0.5 * ((x - x0) / sig) ** 2) * np.exp(1j * (k[0] * x + k[1] * y))
    out = []
    for j in range(2):
        L = env[..., None] * V[:, j][None, None, None, :] * np.ones(shape)[..., None]
        out.append(L / np.sqrt((abs(L) ** 2).sum()))
    return out


def cen(L, R):
    rho = (abs(L) ** 2).sum((1, 2, 3)) + (abs(R) ** 2).sum((1, 2, 3))
    x = np.arange(len(rho))
    return (rho * x).sum() / rho.sum(), rho


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int, default=384)
    ap.add_argument("--nt", type=int, default=16)
    ap.add_argument("--lam", type=float, default=8.0)
    ap.add_argument("--ratio", type=float, default=2.0)
    ap.add_argument("--conf", type=float, default=0.0)
    ap.add_argument("--ky", type=float, default=0.0)
    ap.add_argument("--sig", type=float, default=3.0)
    ap.add_argument("--widths", default="0,1,2,4,8,16")
    a = ap.parse_args()
    t0 = time.time()
    shape = (a.nx, a.nt, a.nt)
    sig, x0, xs = a.sig * a.lam, a.nx // 4, a.nx // 2
    print(
        f"gradwalk: 3D two-component (L, R) BCC walk, hops (+-1,+-1,+-1), periodic {shape}, no mass term; per cell L<->R turn "
        f"theta = |grad zeta| / 2 (half the log change crossed per tick, 1 cell/tick), zeta = (1 - conf) ln(cell size) (conf 1: tick rate scales with size -> matched); "
        f"conf {a.conf}, packet wavelength {a.lam}, ky {a.ky}",
        flush=True,
    )
    zero = np.zeros(shape)
    Ls = packet(shape, a.lam, sig, x0, a.ky)
    j = None
    for i, L in enumerate(Ls):
        c0, _ = cen(L, 0 * L)
        L1, R1 = run(L, 0 * L, zero, 40)
        c1, _ = cen(L1, R1)
        if c1 > c0:
            j = i
            v = (c1 - c0) / 40
            norm = (abs(L1) ** 2).sum() + (abs(R1) ** 2).sum()
    L0 = Ls[j]
    print(
        f"  vacuum (uniform size): pure-L packet moves +x at {v:.4f} cells/tick (walk c = 1/sqrt3 = {1 / np.sqrt(3):.4f} at "
        f"small k); norm {norm:.12f}; R created {(abs(run(L0, 0 * L0, zero, 40)[1]) ** 2).sum():.1e} | {time.time() - t0:.0f}s",
        flush=True,
    )
    steps = int((xs - x0 + 4 * sig) / v)
    x = np.arange(a.nx)[:, None, None] * np.ones(shape)
    sharp = ((a.ratio - 1) / (a.ratio + 1)) ** 2
    print(
        f"  step: cell size x{a.ratio} at x {xs} (and back down at the wrap, out of reach), {steps} ticks; 1D face rule sharp "
        f"limit {sharp:.4f}",
        flush=True,
    )
    for w in [float(u) * a.lam for u in a.widths.split(",")]:
        prof = 0.5 * (1 + (np.tanh((x - xs + 0.5) / w) if w else np.sign(x - xs + 0.5)))
        prof = np.where(
            x < a.nx * 7 // 8,
            prof,
            0.5 * (1 + np.tanh((a.nx * 15 // 16 - x) / max(w, 1))),
        )
        zeta = (1 - a.conf) * np.log(a.ratio) * prof
        th = coupling(zeta)
        L, R = run(L0, 0 * L0, th, steps)
        tot = (abs(L) ** 2).sum() + (abs(R) ** 2).sum()
        back = ((abs(L[:xs]) ** 2).sum() + (abs(R[:xs]) ** 2).sum()) / tot
        print(
            f"    width {w:5.1f} ({w / a.lam:4.2f} wavelengths): max theta {th.max():.4f}, back {back:.3e} (as R "
            f"{(abs(R[:xs]) ** 2).sum() / tot:.3e}), norm {tot:.12f} | {time.time() - t0:.0f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
