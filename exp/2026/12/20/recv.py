import argparse
import time

import numpy as np
from ehlat import curl, curlT, packet


def field_energy(A, v):
    B = curl(A)
    return 0.5 * sum((v[d] ** 2).sum() + (B[d] ** 2).sum() for d in range(3))


def run(a, mode, kap, gam, eth, yoff):
    m = a.m
    dt = a.dt
    A, v = packet(m, a.lam, a.wid * a.lam, (a.x0, m / 2, m / 2), 0, 2, 1.0, dt)
    A = [x.copy() for x in A]
    v = [x.copy() for x in v]
    E0 = field_energy(A, v)
    xr, yr, zr = int(m / 2), int(round(m / 2 + yoff)), int(m / 2)
    zs = np.arange(zr - a.h, zr + a.h + 1)
    w = 1.0 / len(zs)
    k0 = 2 * np.pi / a.lam
    s = dt * np.sin(k0 / 2)
    om0 = 2 * np.arcsin(s) / dt
    q = 0.0
    qd = 0.0
    absorbed = 0.0
    fluence = 0.0
    lit = mode != "thresh"
    tlit = None
    eosc_max = 0.0
    nsteps = int(a.steps)
    for n in range(nsteps):
        B = curl(A)
        C = curlT(B)
        if mode in ("res", "thresh"):
            g = gam if lit else 0.0
            ve = v[2][xr, yr, zs].copy()
            ce = C[2][xr, yr, zs].copy()
            c2 = dt * dt * kap * kap * w / 4
            qn = (
                qd * (1 - 0.5 * g * dt - c2)
                + dt * (-(om0**2) * q - kap * w * (ve.sum() - 0.5 * dt * ce.sum()))
            ) / (1 + 0.5 * g * dt + c2)
            absorbed += g * (0.5 * (qn + qd)) ** 2 * dt
            qm = 0.5 * (qn + qd)
            qd = qn
        for d in range(3):
            v[d] -= dt * C[d]
        if mode in ("res", "thresh"):
            v[2][xr, yr, zs] += dt * kap * w * qm
        if mode == "patch":
            vz = v[2][xr, yr, zs]
            f = np.exp(-gam * dt)
            absorbed += 0.5 * (vz**2).sum() * (1 - f * f)
            v[2][xr, yr, zs] = vz * f
        for d in range(3):
            A[d] += dt * v[d]
        if mode in ("res", "thresh"):
            q += dt * qd
            eosc = 0.5 * qd**2 + 0.5 * om0**2 * q**2
            eosc_max = max(eosc_max, eosc)
            if not lit and eosc > eth * E0:
                lit = True
                tlit = n * dt
        if mode == "none":
            Bn = curl(A)
            u = (
                0.5 * (v[2][xr, yr, zs] ** 2).mean()
                + 0.25 * (Bn[1][xr, yr, zs] ** 2 + Bn[1][xr - 1, yr, zs] ** 2).mean()
            )
            fluence += u * dt
    Ef = field_energy(A, v)
    eosc = 0.5 * qd**2 + 0.5 * om0**2 * q**2
    return dict(
        E0=E0,
        Ef=Ef,
        absorbed=absorbed,
        fluence=fluence,
        eosc=eosc,
        eosc_max=eosc_max,
        tlit=tlit,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=64)
    ap.add_argument("--lam", type=float, default=8.0)
    ap.add_argument("--wid", type=float, default=1.0)
    ap.add_argument("--dt", type=float, default=0.4)
    ap.add_argument("--x0", type=float, default=14.0)
    ap.add_argument("--steps", type=float, default=140)
    ap.add_argument("--h", type=int, default=1)
    ap.add_argument("--mode", default="res")
    ap.add_argument("--kaps", default="0.5")
    ap.add_argument("--gams", default="0.1")
    ap.add_argument("--eths", default="0")
    ap.add_argument("--yoffs", default="0")
    a = ap.parse_args()
    sig = a.wid * a.lam
    area = 2 * np.pi * sig**2
    print(
        f"recv: linear bond/loop lattice m {a.m}, packet lambda {a.lam}, transverse sigma {sig:.1f} (packet area 2 pi sigma^2 "
        f"{area:.0f}, lambda^2 {a.lam ** 2:.0f}), receiver {2 * a.h + 1} bonds along the polarization at the centre line "
        f"+ offset, mode {a.mode}",
        flush=True,
    )
    for yoff in [float(x) for x in a.yoffs.split(",")]:
        t0 = time.time()
        ref = run(a, "none", 0, 0, 0, yoff)
        fl = ref["fluence"] / ref["E0"]
        print(
            f"  offset {yoff:.0f} ({yoff / sig:.2f} sigma): free-packet fluence at receiver / packet energy {fl:.3e} "
            f"(local share x area: 1 bond {fl:.2e}, lambda^2 {fl * a.lam ** 2:.2e}); {time.time() - t0:.0f} s",
            flush=True,
        )
        if a.mode == "none":
            continue
        for kap in [float(x) for x in a.kaps.split(",")]:
            for gam in [float(x) for x in a.gams.split(",")]:
                for eth in [float(x) for x in a.eths.split(",")]:
                    r = run(a, a.mode, kap, gam, eth, yoff)
                    sh = r["absorbed"] / r["E0"]
                    xs = r["absorbed"] / max(ref["fluence"], 1e-300)
                    bal = (r["Ef"] + r["absorbed"] + r["eosc"] - r["E0"]) / r["E0"]
                    lit = (
                        ""
                        if a.mode != "thresh"
                        else (
                            f", lit at {r['tlit']:.1f}"
                            if r["tlit"] is not None
                            else ", never lit"
                        )
                    )
                    print(
                        f"    kappa {kap} gamma {gam} threshold {eth}: taken share {sh:.3e}, cross-section {xs:.1f} bond areas "
                        f"({xs / a.lam ** 2:.3f} lambda^2), still held {r['eosc'] / r['E0']:.1e}, peak held "
                        f"{r['eosc_max'] / r['E0']:.1e}{lit}, balance {bal:+.1e}",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
