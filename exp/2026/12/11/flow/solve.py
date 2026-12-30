import argparse
import time

import numpy as np
from scipy.optimize import minimize

from ring import seed
from rule import Ops, Rule
from steady import gradV


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--amp", type=float, default=5)
    ap.add_argument("--twist", type=float, default=0)
    ap.add_argument("--cap", type=float, default=np.inf)
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--out", default="steady_A.npy")
    ap.add_argument("--init", default="")
    ap.add_argument("--kind", default="adv")
    a = ap.parse_args()
    t0 = time.time()
    o = Ops(a.n)
    r = Rule(o, a.kind, 1.0, a.cap)

    def F(A):
        lin, nl = gradV(r, A)
        return lin - nl

    def G(A):
        f = F(A)
        eps = 1e-6 / max(np.linalg.norm(f), 1e-30) * max(np.linalg.norm(A), 1)
        hv = (F(A + eps * f) - F(A - eps * f)) / (2 * eps)
        return 0.5 * f @ f, hv

    A0 = seed(o, 6, 1.5, a.amp, a.twist * a.amp)
    f0 = np.linalg.norm(F(A0))
    if a.init:
        A0 = np.load(a.init)
    it = [0]

    def cb(A):
        it[0] += 1
        if it[0] % 50 == 0:
            B = o.C @ A
            print(
                f"  iter {it[0]}: residual {np.linalg.norm(F(A)) / f0:.2e} of start, |A| {np.linalg.norm(A):.1f}, |B|^2 {B @ B:.1f}, "
                f"2|M|^2 {2 * r.M(A) @ r.M(A):.1f} | {time.time() - t0:.0f}s",
                flush=True,
            )

    print(
        f"stationary self-feeding state search: minimise |dV/dA|^2, V = 1/2|B|^2 - 1/2|M|^2 (g 1, cap {a.cap}), from the ring seed "
        f"amp {a.amp} twist {a.twist}; |A| start {np.linalg.norm(A0):.1f}. A nontrivial end has |B|^2 = 2|M|^2 (scaling balance)",
        flush=True,
    )
    res = minimize(
        G,
        A0,
        jac=True,
        method="L-BFGS-B",
        callback=cb,
        options=dict(maxiter=a.iters, maxcor=30),
    )
    A = res.x
    np.save(a.out, A)
    w = (o.w(A) ** 2).sum(1)
    x = o.pos - a.n / 2
    rho = np.hypot(x[:, 0], x[:, 1])
    B = o.C @ A
    print(
        f"end: |B|^2 {B @ B:.1f}, 2|M|^2 {2 * r.M(A) @ r.M(A):.1f}, V {0.5 * B @ B - 0.5 * r.M(A) @ r.M(A):.1f}"
    )
    print(
        f"end: residual {np.linalg.norm(F(A)) / f0:.2e}, |A| {np.linalg.norm(A):.2f}, rotation^2 centroid R {(w * rho).sum() / w.sum():.2f}, "
        f"within 3 of R 6 ring {w[np.hypot(rho - 6, x[:, 2]) < 3].sum() / w.sum():.2f}; {res.message}",
        flush=True,
    )


if __name__ == "__main__":
    main()
