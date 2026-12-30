import argparse

import numpy as np
from ehlat import curl, curlT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=48)
    ap.add_argument("--dt", type=float, default=0.4)
    ap.add_argument("--lam", type=float, default=8.0)
    ap.add_argument("--d", type=int, default=4)
    ap.add_argument("--kap", type=float, default=1.0)
    ap.add_argument("--det", type=float, default=0.2)
    ap.add_argument("--eps", default="0")
    ap.add_argument("--beta", type=float, default=-1.0)
    ap.add_argument("--b6", type=float, default=0.0)
    ap.add_argument("--qe", type=float, default=1.0)
    ap.add_argument("--T", type=float, default=600.0)
    ap.add_argument("--h", type=int, default=1)
    ap.add_argument("--open", type=int, default=0)
    ap.add_argument("--gam", type=float, default=0.05)
    ap.add_argument("--ks", type=float, default=0.0)
    a = ap.parse_args()
    m, dt = a.m, a.dt
    k0 = 2 * np.pi / a.lam
    om0 = 2 * np.arcsin(dt * np.sin(k0 / 2)) / dt
    c = m // 2
    sites = [(c, c), (c, c - a.d), (c, c + a.d)]
    zs = np.arange(c - a.h, c + a.h + 1)
    w = 1.0 / len(zs)
    x = np.arange(m)
    X = np.meshgrid(x, x, x, indexing="ij")
    r = np.sqrt(sum((X[i] - c) ** 2 for i in range(3)))
    r0 = m / 2 - 10
    damp = 0.3 * np.clip((r - r0) / 8, 0, 1) ** 2 * a.open
    fac = np.exp(-damp * dt)
    beta = a.beta * om0**2 * a.det / a.qe**2 * 4 / 3
    print(
        f"exch: linear bond/loop lattice m {m} with absorbing outer shell (r > {r0:.0f}); emitter + two receivers (each "
        f"{len(zs)} bonds along z, antenna coupling {a.kap}) in a line across the polarization, spacing {a.d}; resonance "
        f"{om0:.3f} (lambda {a.lam}); emitter starts holding amplitude {a.qe}; receivers start detuned +{a.det:.0%} (squared "
        f"freq) with softening beta {beta:.3g} (x{a.beta}: resonant at amplitude {a.qe}), stabiliser b6 {a.b6}",
        flush=True,
    )
    for eps in [float(s) for s in a.eps.split(",")]:
        sh = (m, m, m)
        A = [np.zeros(sh) for _ in range(3)]
        v = [np.zeros(sh) for _ in range(3)]
        om2 = np.array(
            [om0**2, om0**2 * (1 + a.det * (1 - eps)), om0**2 * (1 + a.det * (1 + eps))]
        )
        bet = np.array([0.0, beta, beta])
        q = np.zeros(3)
        qd = np.array([om0 * a.qe, 0.0, 0.0])
        kept = np.zeros(3)
        g = np.array([0.0, a.gam, a.gam])
        om2b = om2.copy()
        c2 = dt * dt * a.kap * a.kap * w / 4
        lost = 0.0

        def eosc():
            return 0.5 * qd**2 + 0.5 * om2 * q**2 + bet * q**4 / 4 + a.b6 * q**6 / 6

        E0 = eosc().sum()
        hist = []
        nsteps = int(a.T / dt)
        for s in range(nsteps):
            C = curlT(curl(A))
            F = om2 * q + bet * q**3 + a.b6 * q**5
            ve = np.array([v[2][i, j, zs].sum() for i, j in sites])
            ce = np.array([C[2][i, j, zs].sum() for i, j in sites])
            qn = (
                qd * (1 - 0.5 * g * dt - c2)
                + dt * (-F - a.kap * w * (ve - 0.5 * dt * ce))
            ) / (1 + 0.5 * g * dt + c2)
            qm = 0.5 * (qn + qd)
            kept += g * qm**2 * dt
            if a.ks > 0:
                fr = np.clip(kept / (a.ks * E0), 0, 1)
                eo = 0.5 * om2 * q**2
                om2 = om0**2 + (om2b - om0**2) * (1 - fr)
                om2[0] = om0**2
                kept += eo - 0.5 * om2 * q**2
            qd = qn
            for d in range(3):
                v[d] -= dt * C[d]
            for k, (i, j) in enumerate(sites):
                v[2][i, j, zs] += dt * a.kap * w * qm[k]
            for d in range(3):
                e_before = 0.5 * (v[d] ** 2).sum()
                v[d] *= fac
                lost += e_before - 0.5 * (v[d] ** 2).sum()
            for d in range(3):
                A[d] += dt * v[d]
            q = q + dt * qd
            if s % int(round(50 / dt)) == 0:
                hist.append(kept / E0)
        B = curl(A)
        Ef = 0.5 * sum((v[d] ** 2).sum() + (B[d] ** 2).sum() for d in range(3))
        e = eosc() / E0
        kp = kept / E0
        peak = np.max(np.array(hist), axis=0)
        print(
            f"  eps {eps:+.3f} (receiver 1 detuned {a.det * (1 - eps):.3f}, receiver 2 {a.det * (1 + eps):.3f}): final holds "
            f"emitter {e[0]:.3f}, R1 holds {e[1]:.3f} kept {kp[1]:.3f}, R2 holds {e[2]:.3f} kept {kp[2]:.3f}; R1 share of kept "
            f"{kp[1] / max(kp[1] + kp[2], 1e-300):.3f}; lost outward {lost / E0:.3f}, in field {Ef / E0:.3f}, balance "
            f"{e.sum() + kp.sum() + (lost + Ef) / E0 - 1:+.1e}; "
            f"peak R1 {peak[1]:.3f} R2 {peak[2]:.3f}",
            flush=True,
        )
        print(
            "     kept every 50 (-, R1, R2): "
            + " ".join(f"{h[0]:.2f}/{h[1]:.2f}/{h[2]:.2f}" for h in hist),
            flush=True,
        )


if __name__ == "__main__":
    main()
