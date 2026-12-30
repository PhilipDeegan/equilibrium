import argparse
import time

import numpy as np

from rule import Ops, Rule


def seed(o, R, a, amp, twist):
    n = o.n
    c = n / 2
    pc = np.zeros((o.a.shape[0], 3))
    Cc = o.C.tocsr()
    mid = (o.pos[o.ev] + o.d / 2) % n
    for k in range(Cc.shape[0]):
        m = mid[Cc.indices[Cc.indptr[k] : Cc.indptr[k + 1]]]
        pc[k] = (m[0] + ((m - m[0] + n / 2) % n - n / 2)).mean(0)

    def field(x):
        r = x - c
        rho = np.hypot(r[:, 0], r[:, 1])
        phi_hat = (
            np.stack([-r[:, 1], r[:, 0], 0 * rho], 1) / np.maximum(rho, 1e-9)[:, None]
        )
        d2 = (rho - R) ** 2 + r[:, 2] ** 2
        return phi_hat, np.exp(-d2 / (2 * a**2))

    ph, g = field(pc)
    A = o.CT @ (amp * g * np.einsum("ij,ij->i", ph, o.a))
    if twist:
        ph_b, g_b = field(mid)
        A = A + twist * g_b * np.einsum("ij,ij->i", ph_b, o.d)
    return A


def diag(o, A, Pi, r, c):
    w = o.w(A)
    u = o.u(A)
    s = (w * w).sum(1)
    x = o.pos - c
    tot = s.sum()
    rho = np.hypot(x[:, 0], x[:, 1])
    Rm = (s * rho).sum() / tot
    zm = (s * x[:, 2]).sum() / tot
    near = np.hypot(rho - Rm, x[:, 2] - zm) < 3
    return Rm, zm, s[near].sum() / tot, (u * w).sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--R", type=float, default=6)
    ap.add_argument("--a", type=float, default=1.5)
    ap.add_argument("--amps", type=float, nargs="+", default=[0.3, 1, 3])
    ap.add_argument("--twists", type=float, nargs="+", default=[0, 1])
    ap.add_argument("--kinds", nargs="+", default=["lin", "adv"])
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--cap", type=float, default=0.1)
    ap.add_argument("--tend", type=float, default=40)
    ap.add_argument("--dt", type=float, default=0.05)
    a = ap.parse_args()
    t0 = time.time()
    o = Ops(a.n)
    c = a.n / 2
    print(
        f"ring test: n {a.n}, flow circling a ring core (R {a.R}, core {a.a}; rotation along the ring), twist = flow along the ring "
        f"x amp (rotation gains a component around the core, linked); released at rest; adv gamma {a.gamma} cap {a.cap}. Every 5: "
        f"R / z of the rotation^2 centroid, kept = rotation^2 within 3 of it, helicity = sum u.w",
        flush=True,
    )
    for kind in a.kinds:
        rule = Rule(o, kind, a.gamma, a.cap)
        for amp in a.amps:
            for tw in a.twists:
                A = seed(o, a.R, a.a, amp, tw * amp)
                Pi = -(rule.g * rule.M(A)) if kind != "lin" else np.zeros_like(A)
                H0 = rule.energy(A, Pi)
                rows = []
                for s in range(int(round(a.tend / a.dt)) + 1):
                    if s % int(round(5 / a.dt)) == 0:
                        Rm, zm, kept, hel = diag(o, A, Pi, rule, c)
                        rows.append(f"{Rm:4.1f}/{zm:+4.1f}/{kept:.2f}/{hel:+.2e}")
                    A, Pi = rule.step(A, Pi, a.dt)
                print(
                    f"  {kind:3s} amp {amp:4.1f} twist {tw:3.1f}: R/z/kept/helicity: {' '.join(rows)} | energy change "
                    f"{(rule.energy(A, Pi) - H0) / H0:+.1e} | {time.time() - t0:.0f}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
