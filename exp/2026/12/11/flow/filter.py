import argparse
import time

import numpy as np

from beam import modes
from rule import Ops, Rule


def packet(o, lam, sig, a):
    n = o.n
    kc = np.array([2 * np.pi / lam, 0, 0])
    uz, uy, w, k = modes(kc)
    u = (uy + 1j * uz) / np.sqrt(2)
    pos = o.i.astype(float)
    ph = np.exp(1j * (pos @ kc))
    r2 = ((pos - n / 2) ** 2).sum(1)
    Z = ((ph * np.exp(-r2 / (2 * sig**2)))[:, None] * u[None, :]).ravel()
    Z /= np.abs(Z).max()
    return a * Z.real, a * (-1j * w * Z).real


def run(r, A, V, dt, tend):
    Pi = V - (r.g * r.M(A) if r.kind != "lin" else 0)
    H0 = r.energy(A, Pi)
    for s in range(int(round(tend / dt))):
        A, Pi = r.step(A, Pi, dt)
    return A, (r.energy(A, Pi) - H0) / H0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--kinds", nargs="+", default=["adv", "leak"])
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--cap", type=float, default=np.inf)
    ap.add_argument("--amps", type=float, nargs="+", default=[0.01, 0.1, 0.3, 1.0])
    ap.add_argument("--tend", type=float, default=16)
    a = ap.parse_args()
    t0 = time.time()
    o = Ops(a.n)
    lin = Rule(o, "lin")
    print(
        f"flow-rule filter: n {a.n}, circular packet lambda 8 sigma 3, t {a.tend}, gamma {a.gamma}, cap {a.cap}. photon limit = |A - A_lin| / |A_lin| "
        f"(cubic term -> ~amp^2); conservation = relative energy change at dt 0.05 and 0.025 (numerical ~dt^4 shrinks 16x, structural does not)",
        flush=True,
    )
    for kind in a.kinds:
        r = Rule(o, kind, a.gamma, a.cap)
        for amp in a.amps:
            A0, V0 = packet(o, 8, 3, amp)
            Al, _ = run(lin, A0, V0, 0.05, a.tend)
            Ac, e1 = run(r, A0, V0, 0.05, a.tend)
            _, e2 = run(r, A0, V0, 0.025, a.tend)
            dev = np.linalg.norm(Ac - Al) / np.linalg.norm(Al)
            print(
                f"  {kind:5s} amp {amp:5.2f}: photon deviation {dev:.2e} | energy change dt .05 {e1:+.2e}, dt .025 {e2:+.2e} "
                f"(ratio {e1 / e2 if e2 else float('nan'):.1f}) | {time.time() - t0:.0f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
