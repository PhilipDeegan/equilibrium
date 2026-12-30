import argparse

import cont
import numpy as np


def run(lam, sig_w, u, ratio=2.0):
    sig, w = sig_w * lam, u * lam
    x0 = int(6 * sig)
    xs = x0 + int(6 * sig)
    steps = xs - x0 + int(6 * sig)
    nx = xs + steps + int(6 * sig)
    x = np.arange(nx, dtype=float)
    zeta = np.log(ratio) * 0.5 * (1 + np.tanh((x - xs + 0.5) / w))
    th = np.zeros(nx)
    th[1:-1] = np.abs(zeta[2:] - zeta[:-2]) / 4
    c, s = np.cos(th), np.sin(th)
    L = np.exp(-0.5 * ((x - x0) / sig) ** 2) * np.exp(2j * np.pi * x / lam)
    L /= np.sqrt((abs(L) ** 2).sum())
    R = np.zeros_like(L)
    for _ in range(steps):
        Lh = np.roll(L, 1)
        Rh = np.roll(R, -1)
        L, R = c * Lh + 1j * s * Rh, 1j * s * Lh + c * Rh
    return (abs(R) ** 2).sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sig", type=float, default=3.0)
    ap.add_argument("--widths", default="0.25,0.5")
    ap.add_argument("--lams", default="8,16,32,64,128,256")
    a = ap.parse_args()
    for u in map(float, a.widths.split(",")):
        k0, sk = 2 * np.pi, 1 / a.sig
        ks = np.linspace(k0 - 6 * sk, k0 + 6 * sk, 241)
        wt = np.exp(-((ks - k0) ** 2) / sk**2)
        Rc = (np.array([cont.refl(k, u) for k in ks]) * wt).sum() / wt.sum()
        out = [run(int(l), a.sig, u) for l in a.lams.split(",")]
        print(
            f"packet sigma {a.sig} wavelengths, width {u}: continuum {Rc:.4e} | lattice "
            + " ".join(f"{l}:{r:.4e}" for l, r in zip(a.lams.split(","), out))
            + " | rel. error "
            + " ".join(f"{abs(r - Rc) / Rc:.3f}" for r in out),
            flush=True,
        )


if __name__ == "__main__":
    main()
