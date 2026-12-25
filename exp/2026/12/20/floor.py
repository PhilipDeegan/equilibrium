import argparse

import numpy as np
from ehlat import curl
from helix import helix_A, launch
from remain import RField, observe


def mode_omega(shape, kvec):
    F = RField(shape, 10**9, "away", exact=True)
    X = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
    ph = sum(kvec[i] * X[i] for i in range(3))
    kh = np.array(kvec) / np.linalg.norm(kvec)
    pol = np.cross(kh, [0, 0, 1]) if abs(kh[2]) < 0.9 else np.cross(kh, [1, 0, 0])
    pol = pol / np.linalg.norm(pol)
    A = [pol[d] * np.cos(ph) for d in range(3)]
    c = curl(A)
    F.C = [F.C[d] + 1e6 * c[d] for d in range(3)]
    proj = lambda: sum(float((F.C[d] * c[d]).sum()) for d in range(3))
    a = [proj()]
    for _ in range(8):
        F.step()
        a.append(proj())
    a = np.array(a)
    mid = a[1:-1]
    cw = float((mid * (a[:-2] + a[2:])).sum() / (2 * (mid**2).sum()))
    return float(np.arccos(np.clip(cw, -1, 1)))


def theory(kvec, dt=0.5):
    s = np.sqrt(sum(np.sin(k / 2) ** 2 for k in kvec))
    return 2 * np.arcsin(min(dt * s, 1.0)) if dt * s <= 1 else np.nan


def disp(a):
    print(
        "dispersion: exact (unrounded) rule, single plane-wave modes in a periodic box; frequency per step from the mode's own "
        "three-step recurrence; continuum speed 0.5 sites/step; relative phase-speed error dv/v and packet (group) speed "
        "vs cells per wavelength n, three directions; theory = staggered second-order formula",
        flush=True,
    )
    m = 96
    for name, dv, shape in (
        ("axis", (1, 0, 0), (m, 2, 2)),
        ("face diag", (1, 1, 0), (m, m, 2)),
        ("body diag", (1, 1, 1), (m, m, m)),
    ):
        dv = np.array(dv, float)
        rows = []
        for j in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48):
            kvec = 2 * np.pi * j * dv / m
            if any(abs(kvec[i]) > 0 and shape[i] < 3 for i in range(3)):
                continue
            kk = np.linalg.norm(kvec)
            n = 2 * np.pi / kk
            w = mode_omega(shape, kvec)
            dj = 1e-3
            wg = (theory(kvec * (1 + dj)) - theory(kvec * (1 - dj))) / (2 * dj * kk)
            rows.append((n, w / kk / 0.5 - 1, theory(kvec) / kk / 0.5 - 1, wg / 0.5))
        print(
            f"  {name}: "
            + " | ".join(
                f"n {r[0]:.1f}: dv/v {r[1]:+.2e} (theory {r[2]:+.2e}), group {r[3]:.3f}"
                for r in rows
            ),
            flush=True,
        )
        lw = [r for r in rows if r[0] >= 12]
        if lw:
            acoef = np.mean([-r[1] / (2 * np.pi / r[0]) ** 2 for r in lw])
            print(
                f"    long-wave coefficient a in dv/v = -a (k cell)^2: {acoef:.4f} (1/{1 / acoef:.1f})",
                flush=True,
            )


def edge(a):
    print(
        "edge: one-way circular packet (8 wavelengths envelope) near the zone edge, integer carry rule K 1000; packet speed from "
        "the energy centroid (continuum 0.5), share of energy still inside the moving packet window after 600 steps",
        flush=True,
    )
    sh = (2048, 2, 2)
    for n in (2.2, 2.5, 3.0, 4.0, 6.0, 8.0, 16.0):
        F = RField(sh, 10**9, "carry")
        launch(F, helix_A(sh, n, 3 * n, 400, 1000 * n / (2 * np.pi), 1), -1.0)
        e0, _, c0, _, _ = observe(F, n)
        for _ in range(600):
            F.step()
        e, d, c, py, pz = observe(F, n)
        vg = (c - c0) / 600
        x = np.arange(sh[0])
        win = np.abs(x - c) < 4 * 3 * n
        ein = float((py[win] ** 2 + pz[win] ** 2).sum()) / e
        kvec = (2 * np.pi / n, 0, 0)
        dj = 1e-3
        wg = (theory(np.array(kvec) * (1 + dj)) - theory(np.array(kvec) * (1 - dj))) / (
            2 * dj * kvec[0]
        )
        print(
            f"  n {n}: packet speed {vg:.3f} (theory {wg:.3f}), energy {e / e0:.3f}, in packet {ein:.3f}, turn density {d:+.3f}",
            flush=True,
        )
    print(
        "  driven source: one plane drives push at frequency w (per step); energy found > 100 sites away after 800 steps, "
        "relative to the w = 0.5 w_max drive; w_max (axis, zone edge) = 2 arcsin(0.5) = 1.047",
        flush=True,
    )
    wmax = 2 * np.arcsin(0.5)
    ref = None
    for fr in (0.5, 0.8, 0.95, 1.05, 1.2, 1.5, 2.0):
        w = fr * wmax
        F = RField((1024, 2, 2), 10**9, "carry")
        for t in range(800):
            amp = 1000.0 * np.sin(w * t) * min(1.0, t / 50)
            kz = int(round(amp / 2))
            F.np_[2][512] += kz
            F.nm[2][512] -= kz
            F.step()
        p = F.push()
        e = (p[2].astype(float) ** 2 + p[1].astype(float) ** 2).sum(axis=(1, 2)) + sum(
            F.C[d].astype(float) ** 2 for d in range(3)
        ).sum(axis=(1, 2))
        far = float(e[:412].sum() + e[613:].sum())
        near = float(e[505:520].sum())
        if ref is None:
            ref = far
        print(
            f"    w {fr:.2f} w_max: far energy {far / ref:.3e}, near-source {near / ref:.3e}",
            flush=True,
        )


def survive(a):
    print(
        "survive: one-way circular packet (envelope 3 wavelengths) travels 600 sites; shape error vs the unrounded rule, integer "
        "carry rule; shortest wavelength (cells) with error < 0.1 at each count depth K",
        flush=True,
    )
    sh = (1536, 2, 2)
    ns = (2.5, 3, 4, 5, 6, 8, 12, 16, 24)
    for K in (30, 100, 300, 1000, 3000, 10000):
        errs = []
        for n in ns:
            A = helix_A(sh, n, 3 * n, 300, K * n / (2 * np.pi), 1)
            Fx = RField(sh, 10**9, "away", exact=True)
            Fi = RField(sh, 10**9, "carry")
            launch(Fx, A, -1.0)
            launch(Fi, A, -1.0)
            for _ in range(1200):
                Fx.step()
                Fi.step()
            _, _, _, yx, zx = observe(Fx, n)
            _, _, _, yi, zi = observe(Fi, n)
            errs.append(
                np.sqrt(
                    (((yi - yx) ** 2 + (zi - zx) ** 2).sum()) / (yx**2 + zx**2).sum()
                )
            )
        ok = [n for n, e in zip(ns, errs) if e < 0.1]
        print(
            f"  K {K}: "
            + " ".join(f"n{n}:{e:.3f}" for n, e in zip(ns, errs))
            + f" -> shortest surviving n {min(ok) if ok else 'none'}",
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode")
    a = ap.parse_args()
    {"disp": disp, "edge": edge, "survive": survive}[a.mode](a)
