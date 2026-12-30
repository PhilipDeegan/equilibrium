import argparse
import time

import numpy as np

from rule import Ops, Rule


def shift_z(o, A, k):
    n, i = o.n, o.i
    s = (i[:, 0] * n + i[:, 1]) * n + (i[:, 2] + k) % n
    out = np.empty_like(A)
    for d in range(8):
        out[s * 8 + d] = A[np.arange(o.N) * 8 + d]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="l2_untw_c100.npy")
    ap.add_argument("--sep", type=int, default=12)
    ap.add_argument("--weak", type=float, default=0.95)
    ap.add_argument("--partner", choices=["same", "flip", "none"], default="same")
    ap.add_argument("--cap", type=float, default=100)
    ap.add_argument("--dt", type=float, default=0.01)
    ap.add_argument("--tend", type=float, default=40)
    a = ap.parse_args()
    t0 = time.time()
    o = Ops(32)
    r = Rule(o, "lamb2", 1.0, a.cap)
    R = np.load(a.state)
    h = a.sep // 2
    A1 = a.weak * shift_z(o, R, -h)
    A2 = {"same": 1, "flip": -1, "none": 0}[a.partner] * shift_z(o, R, a.sep - h)
    A = A1 + A2
    x = o.pos - 16
    z = x[:, 2]
    w1 = (o.w(A1) ** 2).sum(1)
    w2 = (o.w(A2) ** 2).sum(1) if a.partner != "none" else w1 * 0
    c1, c2 = w1 > 0.05 * w1.max(), w2 > 0.05 * max(w2.max(), 1e-300)
    wA = (o.w(A) ** 2).sum(1)
    sl, su = (wA * (z < a.sep / 2 - h)).sum(), (wA * (z >= a.sep / 2 - h)).sum()
    Pi = -r.M(A)
    H0 = r.energy(A, Pi)
    print(
        f"weak ring (x{a.weak}) at z {-h}, partner {a.partner} at z {a.sep - h}, cap {a.cap}, dt {a.dt}. weak/partner = rotation on "
        f"each ring's start core / the weak ring's start core total; lower/upper = rotation^2 share in z<{a.sep / 2 - h:.0f} / above",
        flush=True,
    )
    for s in range(int(round(a.tend / a.dt)) + 1):
        if s % int(round(2 / a.dt)) == 0:
            w = (o.w(A) ** 2).sum(1)
            lo = (w * (z < a.sep / 2 - h)).sum() / w.sum()
            print(
                f"  t {s * a.dt:5.1f}: weak {w[c1].sum() / w1[c1].sum():.3f}, partner {w[c2].sum() / w1[c1].sum():.3f}, "
                f"lower {lo:.3f}, upper {1 - lo:.3f}, lower/start {(w * (z < a.sep / 2 - h)).sum() / sl:.3f}, upper/start {(w * (z >= a.sep / 2 - h)).sum() / su:.3f}, total/start {w.sum() / wA.sum():.3f}, energy change {(r.energy(A, Pi) - H0) / abs(H0):+.1e} | {time.time() - t0:.0f}s",
                flush=True,
            )
        A, Pi = r.step(A, Pi, a.dt)


if __name__ == "__main__":
    main()
