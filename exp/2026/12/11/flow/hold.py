import argparse
import time

import numpy as np

from ring import seed
from rule import Ops, Rule


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--state", default="steady_A2.npy")
    ap.add_argument("--cap", type=float, default=np.inf)
    ap.add_argument("--tend", type=float, default=30)
    ap.add_argument("--dt", type=float, default=0.02)
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--kind", default="adv")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--bath", type=float, default=0.0)
    ap.add_argument("--bath-only", action="store_true")
    ap.add_argument("--save", default="")
    a = ap.parse_args()
    t0 = time.time()
    o = Ops(a.n)
    r = Rule(o, a.kind, 1.0, a.cap)
    A = np.load(a.state)
    if a.control:
        A = seed(o, 6, 1.5, 5, 0)
    A = a.scale * A + a.noise * np.linalg.norm(A) / np.sqrt(
        A.size
    ) * np.random.default_rng(1).normal(size=A.size)
    x = o.pos - a.n / 2
    rho = np.hypot(x[:, 0], x[:, 1])
    w0 = (o.w(A) ** 2).sum(1)
    core = w0 > 0.05 * w0.max()
    if a.bath > 0:
        Ab = np.random.default_rng(7).normal(size=A.size)
        for _ in range(80):
            Ab -= 0.05 * (o.CT @ (o.C @ Ab))
        Br, Bb = o.C @ A, o.C @ Ab
        Ab *= np.sqrt(a.bath * (Br @ Br) / (Bb @ Bb))
        A = (0 if a.bath_only else A) + Ab
        print(
            f"bath: smoothed random flow (seed 7), circulation energy {a.bath} x the ring's{', ring removed' if a.bath_only else ''}"
        )
    Pi = -r.M(A)
    H0 = r.energy(A, Pi)
    print(
        f"real time from {'the ring seed (control)' if a.control else a.state}, Pi = -g M (no initial change), g 1, cap {a.cap}, dt {a.dt}. "
        f"Every 2: overlap of rotation^2 with the start (1 = unchanged), rotation^2 within |z|<4 and r<12, centroid R/z, |dA/dt|/|A|",
        flush=True,
    )
    for s in range(int(round(a.tend / a.dt)) + 1):
        if s % int(round(2 / a.dt)) == 0:
            w = (o.w(A) ** 2).sum(1)
            ov = (w * w0).sum() / np.sqrt((w * w).sum() * (w0 * w0).sum())
            m = (np.abs(x[:, 2]) < 4) & (np.linalg.norm(x, axis=1) < 12)
            E = Pi + r.M(A)
            print(
                f"  t {s * a.dt:5.1f}: core {w[core].sum() / w0[core].sum():.3f}, overlap {ov:.3f}, kept {w[m].sum() / w.sum():.3f}, R {(w * rho).sum() / w.sum():5.2f} "
                f"z {(w * x[:, 2]).sum() / w.sum():+5.2f}, |E|/|A| {np.linalg.norm(E) / np.linalg.norm(A):.2e}, energy change "
                f"{(r.energy(A, Pi) - H0) / abs(H0):+.1e} | {time.time() - t0:.0f}s",
                flush=True,
            )
            if a.save and s % int(round(10 / a.dt)) == 0:
                np.save(f"{a.save}_t{s * a.dt:03.0f}.npy", A)
        A, Pi = r.step(A, Pi, a.dt)


if __name__ == "__main__":
    main()
