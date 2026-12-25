import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "18" / "relax"))
from pinch3d import Net, bcc_mesh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=40)
    ap.add_argument("--kc", type=float, default=0.25)
    ap.add_argument("--theta", type=float, default=30.0)
    ap.add_argument("--lam", type=float, default=6.0)
    ap.add_argument("--amp", type=float, default=0.02)
    ap.add_argument("--ss", type=float, default=5.0)
    ap.add_argument("--st", type=float, default=7.0)
    ap.add_argument("--x1", type=float, default=18.0)
    ap.add_argument("--x2", type=float, default=36.0)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--T", type=float, default=40.0)
    ap.add_argument("--every", type=int, default=20)
    ap.add_argument("--b", type=float, default=0.0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    t0 = time.time()
    X, L, T, E = bcc_mesh(a.m)
    net = Net(X, L, T, E, 1.0, 1.0, a.b, 0.0)
    vol = L**3
    rho = len(X) / vol
    th = np.radians(a.theta)
    n = np.array([np.cos(th), np.sin(th), 0.0])
    ev = net.wrap(X[E[:, 1]] - X[E[:, 0]])
    eh = ev / np.linalg.norm(ev, axis=1)[:, None]

    def cl(nn, kv, kl):
        return np.sqrt(
            (kv * net.V0.sum() + kl * (net.l0 * (eh @ nn) ** 4).sum()) / vol / rho
        )

    c1 = cl(n, 1.0, 1.0)
    cx = cl(np.array([1.0, 0, 0]), 1.0, 1.0)
    pc = X[T[:, 0]] + sum(net.legs(X)) / 4
    tin = (pc[:, 0] >= a.x1) & (pc[:, 0] < a.x2)
    em = X[E[:, 0]] + 0.5 * ev
    ein = (em[:, 0] >= a.x1) & (em[:, 0] < a.x2)
    net.kV = np.where(tin, a.kc, 1.0)
    net.kL = np.where(ein, a.kc, 1.0)
    c2_snell = c1 * np.sqrt(a.kc)
    s1 = np.sin(th)
    th2 = np.degrees(np.arcsin(min(s1 * np.sqrt(a.kc), 1.0)))
    Rn = ((1 - np.sqrt(a.kc)) / (1 + np.sqrt(a.kc))) ** 2
    print(
        f"slab3d: BCC net m {a.m}, slab x {a.x1}-{a.x2} with cell stiffness x{a.kc} (speeds x{np.sqrt(a.kc):.3f}); compression packet "
        f"wavelength {a.lam}, amplitude {a.amp}, at {a.theta} deg to the slab normal; long-wave compression speed {c1:.3f} along the packet, "
        f"{cx:.3f} along x; expected (linear waves): refracted angle {th2:.1f} deg (Snell), reflected share ~{Rn:.3f} at normal incidence",
        flush=True,
    )
    x0 = a.x1 - 1.5 * a.ss - 2
    p0 = np.array([x0, L / 2 - (a.x1 - x0) * np.tan(th), L / 2])
    d = net.wrap(X - p0)
    s = d @ n
    tvec = np.array([-np.sin(th), np.cos(th), 0.0])
    tt = d @ tvec
    k = 2 * np.pi / a.lam
    env = np.exp(-((s / a.ss) ** 2) - (tt / a.st) ** 2)
    f = a.amp * env * np.cos(k * s)
    fp = a.amp * env * (-k * np.sin(k * s) - 2 * s / a.ss**2 * np.cos(k * s))
    Y = X + f[:, None] * n
    P = (-c1 * fp)[:, None] * n
    nT = len(T)

    def energy_pts(Y, P):
        UV, UL, es = net.strain_energy(Y)
        e = 0.5 * (P**2).sum(1)
        for j in range(4):
            e += np.bincount(T[:, j], UV / 4, len(X))
        for j in range(2):
            e += np.bincount(E[:, j], UL / 2, len(X))
        return e, es

    e0, _ = energy_pts(Y, P)
    E0 = e0.sum()
    xs = X[:, 0]
    reg_in = xs < a.x1
    reg_slab = (xs >= a.x1) & (xs < a.x2)
    reg_out = xs >= a.x2
    iface = np.abs(pc[:, 0] - a.x1) < 1.0
    far = np.abs(pc[:, 0] - (a.x1 + a.x2) / 2) < 1.0
    F = net.forces(Y)
    steps = int(round(a.T / a.dt))
    print(
        f"  packet energy {E0:.4e}; {steps} steps of dt {a.dt}; columns: t | energy share before / in slab / beyond | slab energy centroid x, y | "
        f"incident-side centroid x, y | interface tets (|x - x1| < 1) volume change min / max / mean",
        flush=True,
    )
    hist = []
    for it in range(1, steps + 1):
        P += 0.5 * a.dt * F
        Y += a.dt * P
        F = net.forces(Y)
        P += 0.5 * a.dt * F
        if it % a.every == 0 or it == steps:
            e, es = energy_pts(Y, P)
            tot = e.sum()
            sh = [e[r].sum() / tot for r in (reg_in, reg_slab, reg_out)]

            def cen(r):
                w = e[r]
                return (w * X[r, 0]).sum() / w.sum(), (w * X[r, 1]).sum() / w.sum()

            cs, ci = cen(reg_slab), cen(reg_in)
            hist.append(
                (
                    it * a.dt,
                    *sh,
                    *cs,
                    *ci,
                    es[iface].min(),
                    es[iface].max(),
                    es[iface].mean(),
                    es[far].mean(),
                )
            )
            print(
                f"  t {it * a.dt:6.2f} | {sh[0]:.3f} / {sh[1]:.3f} / {sh[2]:.3f} | {cs[0]:6.2f}, {cs[1]:6.2f} | {ci[0]:6.2f}, {ci[1]:6.2f} | "
                f"{es[iface].min():+.2e} / {es[iface].max():+.2e} / {es[iface].mean():+.2e} | energy {tot / E0 - 1:+.1e} | {time.time() - t0:.0f}s",
                flush=True,
            )
    h = np.array(hist)
    m = h[:, 2] > 0.6 * h[:, 2].max()
    if m.sum() > 3:
        sl = np.polyfit(h[m, 4], h[m, 5], 1)[0]
        print(
            f"  refracted direction from the slab energy centroid track (slab share > 60 % of its peak): {np.degrees(np.arctan(sl)):.1f} deg "
            f"(Snell {th2:.1f}, incident {a.theta}); slab share peak {h[:, 2].max():.3f} (transmitted), "
            f"incident-side share at the slab-share peak {h[np.argmax(h[:, 2]), 1]:.3f} (reflected)",
            flush=True,
        )
    late = h[-max(3, len(h) // 6) :]
    print(
        f"  interface tets after passage: mean volume change {late[:, 10].mean():+.2e} (slab middle {late[:, 11].mean():+.2e}) | {time.time() - t0:.0f}s",
        flush=True,
    )
    if a.out:
        np.savez(a.out, hist=h, Y=Y, P=P, X=X)


if __name__ == "__main__":
    main()
