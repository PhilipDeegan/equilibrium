import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gradwalk"))
from gradwalk import coupling, hop

from equilibrium.substrate.walk import AS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--R0", type=float, default=8.0)
    ap.add_argument("--w", type=float, default=2.0)
    ap.add_argument("--shrink", type=float, default=0.5)
    ap.add_argument("--conf", type=float, default=0.0)
    ap.add_argument("--sig", type=float, default=4.0)
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--every", type=int, default=20)
    ap.add_argument("--absorb", type=float, default=1.5)
    ap.add_argument("--profile", default="dip")
    ap.add_argument("--N", type=int, default=4)
    ap.add_argument("--P", type=float, default=6.0)
    ap.add_argument("--k0", type=float, default=0.0)
    ap.add_argument("--hold", type=float, default=0.0)
    a = ap.parse_args()
    t0 = time.time()
    n = a.n
    g = np.arange(n) - n / 2
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    r = np.sqrt(X**2 + Y**2 + Z**2)
    if a.profile == "dip":
        size = 1 - (1 - a.shrink) * 0.5 * (1 - np.tanh((r - a.R0) / a.w))
    elif a.profile == "onion":
        lay = (r > a.R0) & (r < a.R0 + a.N * a.P)
        size = np.exp(
            np.where(lay, np.log(a.shrink) * np.sin(np.pi * (r - a.R0) / a.P) ** 2, 0.0)
        )
    elif a.profile == "flux":
        from scipy.special import spherical_jn

        k = 4.4934 / a.R0
        x = np.maximum(k * r, 1e-9)
        ct, st = Z / np.maximum(r, 1e-9), np.sqrt(X**2 + Y**2) / np.maximum(r, 1e-9)
        j1 = spherical_jn(1, x)
        dj = spherical_jn(1, x, derivative=True)
        Br = 2 * j1 / x * ct
        Bt = -(j1 / x + dj) * st
        Bp = j1 * st
        B = np.sqrt(Br**2 + Bt**2 + Bp**2) * 0.5 * (1 - np.tanh((r - a.R0) / a.w))
        size = 1 - (1 - a.shrink) * B / B.max()
    else:
        size = np.ones_like(r)
    zeta = (1 - a.conf) * np.log(size)
    th = coupling(zeta)
    rs = 0.375 * n
    damp = np.where(
        r > rs, np.exp(-0.5 * ((r - rs) / (0.5 * n - rs)) ** 2 * a.absorb), 1.0
    )[..., None]
    w0, V = np.linalg.eig(AS.sum(0))
    env = np.exp(-0.5 * (r / a.sig) ** 2) * (np.sinc(a.k0 * r / np.pi) if a.k0 else 1.0)
    L = env[..., None] * V[:, 0][None, None, None, :]
    L /= np.sqrt((abs(L) ** 2).sum())
    R = np.zeros_like(L)
    hold = a.hold or a.R0 + 2 * a.w
    inside = r < hold
    print(
        f"core: profile {a.profile} (size range {size.min():.3f}-{size.max():.3f}), held radius {hold:g}, seed k0 {a.k0}; walk {n}^3, cell size x{a.shrink} for r < {a.R0} (tanh width {a.w}), coupling theta = |grad zeta| / 2, zeta = (1 - conf) "
        f"ln size, conf {a.conf}; max theta {th.max():.4f} at r ~{r[np.unravel_index(th.argmax(), th.shape)]:.1f}; seed pure L, k ~ 0, "
        f"Gaussian sigma {a.sig}; absorbing beyond r {rs:.0f}; 'held' = norm within r < {a.R0 + 2 * a.w:g}",
        flush=True,
    )
    AH = AS.conj().transpose(0, 2, 1)
    c, s = np.cos(th)[..., None], np.sin(th)[..., None]
    out = []
    for t in range(a.steps + 1):
        if t % a.every == 0:
            rho = (abs(L) ** 2).sum(-1) + (abs(R) ** 2).sum(-1)
            held, tot = rho[inside].sum(), rho.sum()
            rr = np.sqrt((rho * r**2).sum() / tot)
            out.append((t, held))
            print(
                f"  t {t:4d}: held {held:.4f} | total {tot:.4f} | R share {(abs(R) ** 2).sum() / tot:.3f} | rms radius {rr:.2f} | "
                f"{time.time() - t0:.0f}s",
                flush=True,
            )
        AL, AR = (AH, AS) if t % 2 else (AS, AH)
        Lh, Rh = hop(L, AL, +1), hop(R, AR, -1)
        L, R = (c * Lh + 1j * s * Rh) * damp, (1j * s * Lh + c * Rh) * damp
    t1, h1 = out[len(out) // 2]
    t2, h2 = out[-1]
    if h1 > 0 and h2 > 0:
        print(
            f"  late leak rate: held x{h2 / h1:.4f} over {t2 - t1} ticks -> lifetime ~{(t2 - t1) / max(np.log(h1 / h2), 1e-12):.0f} ticks"
        )


if __name__ == "__main__":
    main()
