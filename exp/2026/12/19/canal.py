import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "18" / "relax"))
from pinch3d import Net, bcc_mesh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=48)
    ap.add_argument("--kappa", type=float, default=0.2)
    ap.add_argument("--d", type=float, default=16.0)
    ap.add_argument("--wid", type=float, default=1.5)
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--relax", type=int, default=3000)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--amp", type=float, default=0.002)
    ap.add_argument("--pw", type=float, default=1.2)
    ap.add_argument("--out", default="")
    ap.add_argument("--a", type=float, default=0.0)
    ap.add_argument("--load", default="")
    ap.add_argument("--offsets", default="0,4,8")
    ap.add_argument("--span", type=float, default=0.0)
    a = ap.parse_args()
    t0 = time.time()
    X, L, T, E = bcc_mesh(a.m)
    net = Net(X, L, T, E, 1.0, 1.0, 0.0, 0.0)
    c = L / 2
    xa, xb = c - a.d / 2, c + a.d / 2
    srcs = (
        [np.array([xa, c, c]), np.array([xb, c, c])][: a.n]
        if a.n == 2
        else [np.array([xa, c, c])]
    )
    pc0 = X[T[:, 0]] + sum(net.legs(X)) / 4
    nT = np.zeros(len(T))
    for s0 in srcs:
        nT += np.exp(-(net.wrap(pc0 - s0) ** 2).sum(1) / a.wid**2)

    def content_force(Y):
        av, bv, cv = net.legs(Y)
        bc, ca, ab = np.cross(bv, cv), np.cross(cv, av), np.cross(av, bv)
        g = a.kappa * nT**2 / net.V0 / 6
        F = np.zeros_like(Y)
        grads = (-(bc + ca + ab), bc, ca, ab)
        for j in range(4):
            for k in range(3):
                F[:, k] -= np.bincount(T[:, j], g * grads[j][:, k], len(Y))
        return F

    print(
        f"canal: BCC net m {a.m}, {a.n} held content blob(s) (pinch coupling kappa {a.kappa}, width {a.wid}) on the x axis, separation {a.d}; "
        f"damped relaxation {a.relax} steps, then small compression pulses (amp {a.amp}, width {a.pw}) timed along x on the line and on offset lines",
        flush=True,
    )
    Y = X.copy()
    P = np.zeros_like(X)
    if a.load:
        Y = np.load(a.load)["Y0"].copy()
        a.relax = 0
    for it in range(a.relax):
        F = net.forces(Y) + content_force(Y)
        P = 0.97 * (P + a.dt * F)
        Y += a.dt * P
    F = net.forces(Y) + content_force(Y)
    print(
        f"  relaxed: residual force max {np.abs(F).max():.2e}, rms {np.sqrt((F**2).mean()):.2e} | {time.time() - t0:.0f}s",
        flush=True,
    )
    Y0 = Y.copy()
    _, _, es = net.strain_energy(Y0)
    ev0 = net.wrap(X[E[:, 1]] - X[E[:, 0]])
    eh = ev0 / np.linalg.norm(ev0, axis=1)[:, None]
    q = net.length(Y0) / net.l0 - 1
    em = X[E[:, 0]] + 0.5 * ev0
    axial_e = np.abs(eh[:, 0]) > 0.8
    across_e = np.abs(eh[:, 0]) < 0.3
    rpt = np.hypot(pc0[:, 1] - c, pc0[:, 2] - c)
    rpe = np.hypot(em[:, 1] - c, em[:, 2] - c)
    print(
        "  static map along x (line r < 1.2 / offset r 4-5): volume change | axial edge strain | across edge strain",
        flush=True,
    )
    for x in np.arange(c - a.d / 2 - 6, c + a.d / 2 + 6.1, 2.0):
        mt = np.abs(pc0[:, 0] - x) < 1.0
        me = np.abs(em[:, 0] - x) < 1.0
        l1, l2 = rpt < 1.2, (rpt > 4) & (rpt < 5)
        e1, e2 = rpe < 1.2, (rpe > 4) & (rpe < 5)
        print(
            f"   x {x - c:+6.1f}: line {es[mt & l1].mean():+.2e} | {q[me & e1 & axial_e].mean():+.2e} | {q[me & e1 & across_e].mean():+.2e}"
            f"   offset {es[mt & l2].mean():+.2e} | {q[me & e2 & axial_e].mean():+.2e} | {q[me & e2 & across_e].mean():+.2e}",
            flush=True,
        )
    nv = np.zeros(len(X))
    sv = np.zeros(len(X))
    for j in range(4):
        nv += np.bincount(T[:, j], minlength=len(X))
        sv += np.bincount(T[:, j], es, len(X))
    Mload = np.maximum(1 + a.a * sv / nv, 0.2)
    print(
        f"  size->time link a {a.a}: cell inertia on the line at the midpoint {Mload[(np.abs(X[:, 0] - c) < 1) & (np.hypot(X[:, 1] - c, X[:, 2] - c) < 1.2)].mean():.6f}, "
        f"at the blobs {Mload[(np.abs(X[:, 0] - xa) < 1) & (np.hypot(X[:, 1] - c, X[:, 2] - c) < 1.2)].mean():.4f}",
        flush=True,
    )
    res = {}
    for lab, off in [
        (f"offset {o}" if float(o) else "line", float(o)) for o in a.offsets.split(",")
    ]:
        for pre in (("loaded", "plain") if (not a.span or not res) else ("loaded",)):
            Yb = (Y0 if pre == "loaded" else X).copy()
            cf = content_force if pre == "loaded" else (lambda Yq: 0.0)
            x0 = c - a.span / 2 if a.span else xa + 2.0
            x1 = c + a.span / 2 if a.span else xb - 2.0
            d = net.wrap(X - np.array([x0, c + off, c]))
            env = np.exp(
                -((d[:, 0] / a.pw) ** 2) - (d[:, 1] ** 2 + d[:, 2] ** 2) / 2.0**2
            )
            Yp = Yb.copy()
            Yp[:, 0] += a.amp * env
            Pp = np.zeros_like(X)
            Pp[:, 0] = a.amp * env * 2 * d[:, 0] / a.pw**2 * 1.37 * 0 + 0.0
            det = (np.abs(X[:, 0] - x1) < 0.6) & (
                np.hypot(X[:, 1] - c - off, X[:, 2] - c) < 1.5
            )
            Fq = net.forces(Yp) + cf(Yp)
            Mq = (Mload if pre == "loaded" else np.ones(len(X)))[:, None]
            tr = []
            steps = int(((x1 - x0) + 4) / 1.0 / a.dt)
            for it in range(1, steps + 1):
                Pp += 0.5 * a.dt * Fq
                Yp += a.dt * Pp / Mq
                Fq = net.forces(Yp) + cf(Yp)
                Pp += 0.5 * a.dt * Fq
                tr.append(np.abs(Pp[det, 0] / Mq[det, 0]).mean())
            tr = np.array(tr)
            th = 0.3 * tr.max()
            k = np.argmax(tr > th)
            frac = (th - tr[k - 1]) / (tr[k] - tr[k - 1]) if k > 0 else 0.0
            res[(lab, pre)] = ((k + frac) * a.dt, tr.max())
        pk = (
            (lab, "plain")
            if (lab, "plain") in res
            else next(k for k in res if k[1] == "plain")
        )
        tl, tp = res[(lab, "loaded")][0], res[pk][0]
        dist = x1 - x0
        print(
            f"  pulse along {lab}: first arrival (30 % of peak) over {dist:.1f}: loaded {tl:.4f} vs plain {tp:.4f} (speed ratio {tp / tl:.5f}); "
            f"peak signal loaded {res[(lab, 'loaded')][1]:.3e} vs plain {res[pk][1]:.3e} | {time.time() - t0:.0f}s",
            flush=True,
        )
    if a.out:
        np.savez(a.out, Y0=Y0, X=X, es=es, q=q)


if __name__ == "__main__":
    main()
