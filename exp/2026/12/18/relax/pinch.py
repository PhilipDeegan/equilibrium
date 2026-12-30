import argparse
import time
from pathlib import Path

import numpy as np


def tri_mesh(m):
    J, I = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
    X = (
        np.stack([I + 0.5 * (J % 2), J * np.sqrt(3) / 2], -1)
        .reshape(-1, 2)
        .astype(float)
    )
    idx = lambda i, j: (j % m) * m + (i % m)
    T = []
    for j in range(m):
        for i in range(m):
            if j % 2 == 0:
                T += [
                    (idx(i, j), idx(i + 1, j), idx(i, j + 1)),
                    (idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)),
                ]
            else:
                T += [
                    (idx(i, j), idx(i + 1, j + 1), idx(i, j + 1)),
                    (idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)),
                ]
    T = np.array(T)
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    E = np.unique(np.sort(E, 1), axis=0)
    return X, (float(m), m * np.sqrt(3) / 2), T, E


class Net:
    def __init__(self, X, box, T, E, kA, kL, b, delta, M):
        self.X0, self.box, self.T, self.E = X, np.array(box), T, E
        self.kA, self.kL, self.b, self.delta, self.M = kA, kL, b, delta, M
        self.n = len(X)
        self.A0 = self.area(X)
        self.l0 = self.length(X)

    def wrap(self, d):
        return d - self.box * np.round(d / self.box)

    def tri(self, X):
        p0 = X[self.T[:, 0]]
        return (
            p0,
            p0 + self.wrap(X[self.T[:, 1]] - p0),
            p0 + self.wrap(X[self.T[:, 2]] - p0),
        )

    def area(self, X):
        p0, p1, p2 = self.tri(X)
        a, c = p1 - p0, p2 - p0
        return 0.5 * (a[:, 0] * c[:, 1] - a[:, 1] * c[:, 0])

    def length(self, X):
        return np.linalg.norm(self.wrap(X[self.E[:, 1]] - X[self.E[:, 0]]), axis=1)

    def rest(self, s):
        if self.delta > 0:
            return self.delta * np.round(s / self.delta)
        return 0.0

    def strain_energy(self, X):
        A = self.area(X)
        s = A / self.A0 - 1
        e = s - self.rest(s)
        UA = self.kA * self.A0 * (0.5 * e**2 + 0.25 * self.b * e**4)
        l = self.length(X)
        q = l / self.l0 - 1
        UL = self.kL * self.l0 * (0.5 * q**2 + 0.25 * self.b * q**4)
        return UA, UL, s

    def forces(self, X):
        p0, p1, p2 = self.tri(X)
        A = 0.5 * (
            (p1 - p0)[:, 0] * (p2 - p0)[:, 1] - (p1 - p0)[:, 1] * (p2 - p0)[:, 0]
        )
        s = A / self.A0 - 1
        e = s - self.rest(s)
        gA = self.kA * (e + self.b * e**3)
        F = np.zeros_like(X)
        P = (p0, p1, p2)
        for j in range(3):
            pj, pk = P[(j + 1) % 3], P[(j + 2) % 3]
            dA = 0.5 * np.stack([pj[:, 1] - pk[:, 1], pk[:, 0] - pj[:, 0]], 1)
            for c in range(2):
                F[:, c] -= np.bincount(self.T[:, j], gA * dA[:, c], self.n)
        dv = self.wrap(X[self.E[:, 1]] - X[self.E[:, 0]])
        l = np.linalg.norm(dv, axis=1)
        q = l / self.l0 - 1
        gl = self.kL * (q + self.b * q**3)
        u = dv / l[:, None]
        for c in range(2):
            F[:, c] += np.bincount(self.E[:, 0], gl * u[:, c], self.n) - np.bincount(
                self.E[:, 1], gl * u[:, c], self.n
            )
        return F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=240)
    ap.add_argument("--kind", default="lin")
    ap.add_argument("--b", type=float, default=10.0)
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--depth", type=float, default=0.1)
    ap.add_argument("--wid", type=float, default=4.0)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--t", type=float, default=120.0)
    ap.add_argument("--ring", type=float, default=30.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--f", type=float, default=0.0)
    a = ap.parse_args()
    t0 = time.time()
    X, box, T, E = tri_mesh(a.m)
    b = a.b if a.kind in ("stiff", "both") else 0.0
    delta = a.delta if a.kind in ("levels", "both") else 0.0
    net = Net(X, box, T, E, 1.0, 1.0, b, delta, 1.0)
    c0 = np.array(box) / 2
    r = X - c0
    rr = np.linalg.norm(r, axis=1)
    d = a.depth * a.wid / 2
    prof = r / a.wid * np.exp(-(rr**2) / a.wid**2)[:, None]
    Y = X - d * prof if a.f <= 0 else X.copy()
    V = np.zeros_like(X)
    pc = (X[T[:, 0]] + X[T[:, 1]] + X[T[:, 2]]) / 3
    rc = np.linalg.norm(net.wrap(pc - c0), axis=1)
    re = np.linalg.norm(net.wrap(0.5 * (X[E[:, 0]] + X[E[:, 1]]) - c0), axis=1)
    core_t = rc < a.wid
    UA, UL, s = net.strain_energy(Y)
    E0 = UA.sum() + UL.sum()
    s_core0 = s[core_t].mean()
    ring_v = np.abs(rr - a.ring) < 1.0
    ant = rr < a.wid
    nr = r[ring_v] / rr[ring_v, None]
    R1 = 3 * a.wid
    print(
        f"pinch: periodic triangular cell net m {a.m} ({len(X)} cells' vertices, {len(T)} triangles), box {box[0]:.0f}x{box[1]:.1f} (edge {min(box) / 2:.0f} from pinch); "
        f"cells: area pressure + edge tension, kind {a.kind} (stiffening b {b}, rest-size levels delta {delta}); pinch = inward squeeze of width {a.wid}, "
        f"core area strain {s_core0:+.3f} (requested depth {a.depth}), energy put in {E0:.4e}; released from rest; ring at r {a.ring} | {time.time() - t0:.0f}s",
        flush=True,
    )
    F = net.forces(Y)
    steps = int(round(a.t / a.dt))
    rec = []
    for it in range(1, steps + 1):
        V += 0.5 * a.dt * F
        Y += a.dt * V
        if a.f > 0:
            ph = 2 * np.pi * a.f * it * a.dt
            Y[ant] = X[ant] - d * np.sin(ph) * prof[ant]
            V[ant] = -d * 2 * np.pi * a.f * np.cos(ph) * prof[ant]
        F = net.forces(Y)
        V += 0.5 * a.dt * F
        if it % 5 == 0:
            UA, UL, s = net.strain_energy(Y)
            K = 0.5 * (V**2).sum(1)
            tot = UA.sum() + UL.sum() + K.sum()
            ein = UA[rc < R1].sum() + UL[re < R1].sum() + K[rr < R1].sum()
            vr = (V[ring_v] * nr).sum(1).mean()
            lev = int((np.round(s / delta) != 0).sum()) if delta > 0 else 0
            eout = UA[rc >= R1].sum() + UL[re >= R1].sum() + K[rr >= R1].sum()
            rec.append(
                (
                    it * a.dt,
                    s[core_t].mean(),
                    ein / E0,
                    vr,
                    tot / E0 - 1,
                    lev,
                    UA[rc < R1].sum() / E0,
                    eout,
                )
            )
    R = np.array(rec)
    tt, sc, ein, vr = R[:, 0], R[:, 1], R[:, 2], R[:, 3]
    arr = tt[np.argmax(np.abs(vr))]
    w = (tt > 0) & (tt < arr + 25)
    sig = vr[w] - vr[w].mean()
    sp = np.abs(np.fft.rfft(sig * np.hanning(len(sig)), 8 * len(sig))) ** 2
    fr = np.fft.rfftfreq(8 * len(sig), tt[1] - tt[0])
    fpk = fr[np.argmax(sp[1:]) + 1]
    fcen = (fr * sp).sum() / sp.sum()
    zc = np.where(np.diff(np.sign(sc - sc[-50:].mean())) != 0)[0]
    per = 2 * np.mean(np.diff(tt[zc[:6]])) if len(zc) > 2 else np.nan
    if a.f > 0:
        eo = R[:, 7]
        win = (tt > a.ring / 1.5 * 0.5) & (tt < a.ring / 1.5 * 0.5 + 10 / a.f + 10)
        P = np.polyfit(tt[win], eo[win], 1)[0] if win.sum() > 3 else np.nan
        k0 = np.argmin(np.abs(fr - a.f))
        harm = [sp[np.argmin(np.abs(fr - h * a.f))] / sp[k0] for h in (2, 3)]
        lv = int(R[-1, 5])
        print(
            f"antenna f {a.f}: drive amplitude (core strain) {a.depth}, radiated power {P:.4e} (energy per drive cycle {P / a.f:.4e}); ring spectrum peak {fpk:.4f}, "
            f"harmonics 2f/f {harm[0]:.2e}, 3f/f {harm[1]:.2e}; ring signal rms {sig.std():.3e}; cells off rest level at end {lv}, max {int(R[:, 5].max())} | {time.time() - t0:.0f}s",
            flush=True,
        )
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            np.savez(a.out, rec=R, Y=Y, V=V, X=X, T=T)
        return
    for q in (2, 5, 10, 20, 40, 80, 120):
        k = np.argmin(np.abs(tt - q))
        print(
            f"  t {tt[k]:6.1f}: energy within r {R1:.0f} {ein[k]:.4f} of input (pressure part {R[k, 6]:.4f}) | core strain {sc[k]:+.4f} | cells off rest level {int(R[k, 5])} | total-1 {R[k, 4]:+.1e}",
            flush=True,
        )
    print(
        f"  ring r {a.ring}: first arrival t {arr:.1f} (speed {a.ring / arr:.2f}); ripple peak frequency {fpk:.4f}, centroid {fcen:.4f}; core oscillation period {per:.2f} "
        f"(zero crossings {len(zc)}); remnant core strain {sc[-50:].mean():+.4f}, energy left within r {R1:.0f} {ein[-50:].mean():.4f} | {time.time() - t0:.0f}s",
        flush=True,
    )
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        np.savez(a.out, rec=R, Y=Y, V=V, X=X, T=T)


if __name__ == "__main__":
    main()
