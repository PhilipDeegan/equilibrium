import argparse
import pathlib
import time

import numpy as np

from collide import packet, vortex_count
from model2 import TwoPair


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--lam", type=float, default=8)
    ap.add_argument("--sig", type=float, default=4)
    ap.add_argument("--q", type=float, default=0.3)
    ap.add_argument("--n0", type=float, default=0.2)
    ap.add_argument("--g", type=float, default=1.0)
    ap.add_argument("--q2s", type=float, nargs="+", default=[0.0, 0.3, -0.3])
    ap.add_argument("--g2", type=float, default=2.5)
    ap.add_argument("--n2", type=float, default=0.2)
    ap.add_argument("--g12", type=float, default=5.0)
    ap.add_argument("--eps", type=float, default=1e-3)
    ap.add_argument("--amps", type=float, nargs="+", default=[1.5, 2, 3])
    ap.add_argument("--modes", nargs="+", default=["opposite", "same"])
    ap.add_argument("--tend", type=float, default=60)
    ap.add_argument("--dt", type=float, default=0.02)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--save", default="")
    a = ap.parse_args()
    t0 = time.time()
    off = 9
    xi = np.sqrt(1 / (a.g * a.n0))
    print(
        f"photon collision, two pair fields (stand-in context): n {a.n}, psi1 q {a.q} n0 {a.n0} g {a.g} (xi {xi:.2f}); "
        f"psi2 g2 {a.g2} n2 {a.n2} g12 {a.g12}: bulk mu2 {a.g2 * a.n2 - a.g12 * a.n0:+.2f}, core mu2 {a.g2 * a.n2:+.2f}; "
        f"psi2 starts uniform at {a.eps} sqrt(n2) (a faint background, imposed); packets lambda {a.lam} sigma {a.sig} at n/2 -+ {off}. "
        f"v1 = psi1 vortex plaquettes, v2 = psi2 vortex plaquettes, Qc = psi2 in psi1-depleted sites (|psi1|^2 < 0.3 n0), every 5",
        flush=True,
    )
    for q2 in a.q2s:
        for mode in a.modes:
            for amp in a.amps:
                m = TwoPair(
                    a.n,
                    kappa=1.0,
                    g=a.g,
                    n0=a.n0,
                    q=a.q,
                    kappa2=1.0,
                    g2=a.g2,
                    n2=a.n2,
                    q2=q2,
                    g12=a.g12,
                )
                if a.fast:
                    from fast import accelerate2

                    accelerate2(m)
                M2 = 2 * a.q**2 * a.n0
                A1, E1 = packet(m, a.lam, a.n / 2 - off, 1, 1, a.sig, amp, M2)
                A2, E2 = packet(
                    m,
                    a.lam,
                    a.n / 2 + off,
                    -1,
                    1 if mode == "same" else -1,
                    a.sig,
                    amp,
                    M2,
                )
                A, E = A1 + A2, E1 + E2
                p1 = np.sqrt(a.n0) * np.ones(2 * m.N, complex)
                p2 = a.eps * np.sqrt(a.n2) * np.ones(2 * m.N, complex)
                H0 = m.energy(A, E, p1, p2)
                rows = []
                snaps = []
                for s in range(int(a.tend / a.dt) + 1):
                    if s % int(5 / a.dt) == 0:
                        r1, r2 = np.abs(p1) ** 2, np.abs(p2) ** 2
                        m.q, q1 = q2, m.q
                        v2 = (
                            vortex_count(m, p2, A, m.C) if r2.max() > 1e-3 * a.n2 else 0
                        )
                        m.q = q1
                        if a.save:
                            snaps.append(
                                (
                                    s * a.dt,
                                    A.copy(),
                                    p1.astype(np.complex64),
                                    p2.astype(np.complex64),
                                )
                            )
                        rows.append(
                            f"{vortex_count(m, p1, A, m.C)}/{v2}/{r2[r1 < 0.3 * a.n0].sum():.1f}"
                        )
                    A, E, p1, p2 = m.step(A, E, p1, p2, a.dt)
                if a.save:
                    out = pathlib.Path(a.save)
                    out.mkdir(parents=True, exist_ok=True)
                    np.savez(
                        out / f"q2_{q2:+.2f}_{mode}_amp{amp:.1f}.npz",
                        t=np.array([x[0] for x in snaps]),
                        A=np.array([x[1] for x in snaps], np.float32),
                        p1=np.array([x[2] for x in snaps]),
                        p2=np.array([x[3] for x in snaps]),
                        n=a.n,
                        q=a.q,
                        q2=q2,
                        n0=a.n0,
                        n2=a.n2,
                    )
                print(
                    f"  q2 {q2:+.2f} {mode:8s} amp {amp:4.1f}: v1/v2/Qc every 5: {' '.join(rows)} | psi2 max "
                    f"{np.abs(p2).max() ** 2 / a.n2:.2f} n2 | drift {(m.energy(A, E, p1, p2) - H0) / H0:+.1e} | {time.time() - t0:.0f}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
