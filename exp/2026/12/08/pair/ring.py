import sys
import time

import numpy as np

from model import PairGauge

n = int(sys.argv[1]) if len(sys.argv) > 1 else 48
R = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
qs = [float(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0.0, 0.4]
print(
    "IC: "
    + (
        "gauge-consistent (A = grad theta / q outside the core, flux confined)"
        if "--ano" in sys.argv
        else "A = 0"
    ),
    flush=True,
)
kappa, g, n0, dt, tend = 1.0, 0.1, 1.0, 0.02, 60.0
xi = np.sqrt(kappa / (g * n0))
v_gp = kappa / R * (np.log(8 * R / xi) - 0.615)
print(
    f"pair field + gauge lattice, vortex ring R {R} in {n}^3 (periodic), kappa {kappa}, g {g}, n0 {n0}: "
    f"xi {xi:.2f}; continuum benchmark ring speed (kappa/R)(ln(8R/xi) - 0.615) = {v_gp:.3f}",
    flush=True,
)
for q in qs:
    t0 = time.time()
    m = PairGauge(n, kappa=kappa, g=g, n0=n0, q=q)
    p = m.sites() - n / 2 + 0.25
    rho = np.hypot(p[:, 0], p[:, 1])
    th = np.arctan2(p[:, 2], rho - R) - np.arctan2(p[:, 2], rho + R)
    d1 = np.hypot(rho - R, p[:, 2])
    psi = np.sqrt(n0) * np.tanh(d1 / (np.sqrt(2) * xi)) * np.exp(1j * th)
    A = np.zeros(8 * m.N)
    if q and "--ano" in sys.argv:
        dth = (th[m.od] - th[m.ev] + np.pi) % (2 * np.pi) - np.pi
        mid = 0.5 * (d1[m.od] + d1[m.ev])
        lamq = 1 / np.sqrt(2 * kappa * q * q * n0)
        A = dth / q * np.tanh(mid / lamq) ** 2
    E = np.zeros(8 * m.N)
    if q and "--relaxA" in sys.argv:
        for s_ in range(int(40 / dt)):
            dA, dE, _ = m.rhs(A, E, psi)
            E = (E + dt * dE) * (1 - 0.5 * dt)
            A = A + dt * E
        print(
            f"  gauge field relaxed with psi frozen (t 40, damping 0.5): max |E| {np.abs(E).max():.1e}",
            flush=True,
        )
    H0 = m.energy(A, E, psi)
    lam = 1 / np.sqrt(2 * kappa * q * q * n0) if q else np.inf
    print(f"  q {q} (screening length {lam:.2f}):", flush=True)
    rows = []
    for s in range(int(tend / dt) + 1):
        if s % int(10 / dt) == 0:
            dens = np.abs(psi) ** 2
            core = dens < 0.3 * n0
            zc = p[core, 2].mean() if core.any() else np.nan
            rc = rho[core].mean() if core.any() else np.nan
            Bq = m.C @ A
            eB = 0.5 * (Bq**2).sum()
            pp = np.tile(m.i.astype(float) - n / 2 + 0.25, (24, 1))
            dcore = np.hypot(
                np.hypot(pp[:, 0], pp[:, 1]) - (rc if rc == rc else R),
                pp[:, 2] - (zc if zc == zc else 0),
            )
            fB = 0.5 * (Bq[dcore < 2 * xi] ** 2).sum() / max(eB, 1e-30)
            rows.append((s * dt, zc, rc))
            print(
                f"    t {s * dt:5.1f}: core cells {core.sum():5d}, ring radius {rc:6.2f}, ring z {zc:+6.2f}; "
                f"magnetic energy {eB:.3e} ({fB:.2f} within 2 xi of core); total energy drift {(m.energy(A, E, psi) - H0) / H0:+.1e}; "
                f"{time.time() - t0:.0f}s",
                flush=True,
            )
        A, E, psi = m.step(A, E, psi, dt)
    r = np.array(rows)
    v = np.polyfit(r[1:, 0], r[1:, 1], 1)[0]
    print(
        f"  q {q}: ring speed {v:+.3f} (benchmark {v_gp:.3f}), radius {r[0, 2]:.2f} -> {r[-1, 2]:.2f}",
        flush=True,
    )
