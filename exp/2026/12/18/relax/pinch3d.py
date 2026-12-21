import argparse
import time
from pathlib import Path

import numpy as np


def bcc_mesh(m):
    g = np.arange(m)
    I, J, K = np.meshgrid(g, g, g, indexing="ij")
    I, J, K = I.ravel(), J.ravel(), K.ravel()
    corner = lambda i, j, k: ((i % m) * m + (j % m)) * m + (k % m)
    centre = lambda i, j, k: m**3 + corner(i, j, k)
    X = np.concatenate([np.stack([I, J, K], 1), np.stack([I, J, K], 1) + 0.5]).astype(
        float
    )
    T = []
    for ax in range(3):
        e = np.zeros(3, int)
        e[ax] = 1
        u = np.zeros(3, int)
        u[(ax + 1) % 3] = 1
        v = np.zeros(3, int)
        v[(ax + 2) % 3] = 1
        c0 = centre(I, J, K)
        c1 = centre(I + e[0], J + e[1], K + e[2])
        sq = [np.zeros(3, int), u, u + v, v]
        for q in range(4):
            a, b = e + sq[q], e + sq[(q + 1) % 4]
            T.append(
                np.stack(
                    [
                        c0,
                        c1,
                        corner(I + a[0], J + a[1], K + a[2]),
                        corner(I + b[0], J + b[1], K + b[2]),
                    ],
                    1,
                )
            )
    T = np.concatenate(T)
    E = np.concatenate([T[:, [i, j]] for i in range(4) for j in range(i + 1, 4)])
    E = np.unique(np.sort(E, 1), axis=0)
    return X, float(m), T, E


class Net:
    def __init__(self, X, L, T, E, kV, kL, b, delta):
        self.L, self.E, self.kV, self.kL, self.b, self.delta = L, E, kV, kL, b, delta
        self.n = len(X)
        self.am = 0.0
        self.T = T
        V = self.vol(X)
        sw = V < 0
        self.T[sw] = self.T[sw][:, [0, 1, 3, 2]]
        self.V0 = np.abs(V)
        self.l0 = self.length(X)

    def wrap(self, d):
        return d - self.L * np.round(d / self.L)

    def legs(self, X):
        p0 = X[self.T[:, 0]]
        return [self.wrap(X[self.T[:, j]] - p0) for j in (1, 2, 3)]

    def vol(self, X):
        a, b, c = self.legs(X)
        return np.einsum("ij,ij->i", a, np.cross(b, c)) / 6

    def length(self, X):
        return np.linalg.norm(self.wrap(X[self.E[:, 1]] - X[self.E[:, 0]]), axis=1)

    def rest(self, s):
        return self.delta * np.round(s / self.delta) if self.delta > 0 else 0.0

    def strain_energy(self, X):
        s = self.vol(X) / self.V0 - 1
        e = s - self.rest(s)
        if self.am != 0:
            z = np.maximum(1 + self.am * e, 0.1)
            UV = self.kV * self.V0 * (e / self.am - np.log(z) / self.am**2)
        else:
            UV = self.kV * self.V0 * (0.5 * e**2 + 0.25 * self.b * e**4)
        q = self.length(X) / self.l0 - 1
        UL = self.kL * self.l0 * (0.5 * q**2 + 0.25 * self.b * q**4)
        return UV, UL, s

    def forces(self, X):
        a, b, c = self.legs(X)
        bc, ca, ab = np.cross(b, c), np.cross(c, a), np.cross(a, b)
        V = np.einsum("ij,ij->i", a, bc) / 6
        s = V / self.V0 - 1
        e = s - self.rest(s)
        if self.am != 0:
            g = (self.kV * e / np.maximum(1 + self.am * e, 0.1) / 6)[:, None]
        else:
            g = (self.kV * (e + self.b * e**3) / 6)[:, None]
        F = np.zeros_like(X)
        grads = (-(bc + ca + ab), bc, ca, ab)
        for j in range(4):
            for k in range(3):
                F[:, k] -= np.bincount(self.T[:, j], g[:, 0] * grads[j][:, k], self.n)
        dv = self.wrap(X[self.E[:, 1]] - X[self.E[:, 0]])
        l = np.linalg.norm(dv, axis=1)
        q = l / self.l0 - 1
        gl = self.kL * (q + self.b * q**3)
        u = dv / l[:, None]
        for k in range(3):
            F[:, k] += np.bincount(self.E[:, 0], gl * u[:, k], self.n) - np.bincount(
                self.E[:, 1], gl * u[:, k], self.n
            )
        return F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=48)
    ap.add_argument("--kind", default="lin")
    ap.add_argument("--b", type=float, default=10.0)
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--depth", type=float, default=0.1)
    ap.add_argument("--wid", type=float, default=1.5)
    ap.add_argument("--dt", type=float, default=0.04)
    ap.add_argument("--t", type=float, default=30.0)
    ap.add_argument("--ring", type=float, default=8.0)
    ap.add_argument("--f", type=float, default=0.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--dipole", type=int, default=0)
    ap.add_argument("--k0", type=float, default=0.0)
    ap.add_argument("--per", type=float, default=0.0)
    a = ap.parse_args()
    t0 = time.time()
    N0 = 0
    if a.k0 > 0:
        x, v, last, cr = 1.0, 0.0, 0, []
        for i in range(1, 200000):
            v -= 0.5 * a.dt * a.k0 * x
            x0 = x
            x += a.dt * v
            v -= 0.5 * a.dt * a.k0 * x
            if x0 > 0 >= x or x0 < 0 <= x:
                cr.append(i)
            if len(cr) == 21:
                break
        N0 = (cr[-1] - cr[0]) / 10
        if a.per > 0:
            a.f = 1.0 / (a.per * N0 * a.dt)
    X, L, T, E = bcc_mesh(a.m)
    b = a.b if a.kind in ("stiff", "both") else 0.0
    delta = a.delta if a.kind in ("levels", "both") else 0.0
    net = Net(X, L, T, E, 1.0, 1.0, b, delta)
    c0 = np.full(3, L / 2)
    r = X - c0
    rr = np.linalg.norm(r, axis=1)
    d = a.depth * a.wid / 2
    prof = r / a.wid * np.exp(-(rr**2) / a.wid**2)[:, None]
    Y = X - d * prof if a.f <= 0 else X.copy()
    V = np.zeros_like(X)
    pc = X[net.T[:, 0]] + sum(net.legs(X)) / 4
    rc = np.linalg.norm(net.wrap(pc - c0), axis=1)
    re = np.linalg.norm(
        net.wrap(X[E[:, 0]] + 0.5 * net.wrap(X[E[:, 1]] - X[E[:, 0]]) - c0), axis=1
    )
    R1 = 3 * a.wid
    core_t = rc < a.wid
    ant = rr < a.wid
    ring_v = np.abs(rr - a.ring) < 0.75
    nr = r[ring_v] / rr[ring_v, None]
    gz = np.zeros_like(X)
    gz[:, 2] = np.exp(-(rr**2) / a.wid**2)
    UV, UL, s = net.strain_energy(Y)
    E0 = UV.sum() + UL.sum()
    print(
        f"pinch3d: periodic BCC cell net m {a.m} ({len(X)} vertices, {len(net.T)} tetrahedral cells, {len(E)} edges), box {L:.0f} (edge {L / 2:.0f} from centre); "
        f"cells: volume pressure + edge tension, kind {a.kind} (stiffening b {b}, rest-size levels delta {delta}); "
        + (
            f"antenna: pulsating patch width {a.wid}, frequency {a.f}, displacement {d:.4f}"
            if a.f > 0
            else f"pinch width {a.wid}, core volume strain {s[core_t].mean():+.3f}, energy put in {E0:.4e}"
        )
        + f"; ring at r {a.ring} | {time.time() - t0:.0f}s",
        flush=True,
    )
    E0 = E0 if E0 > 0 else 1.0
    F = net.forces(Y) - a.k0 * net.wrap(Y - X)
    steps = int(round(a.t / a.dt))
    rec = []
    for it in range(1, steps + 1):
        V += 0.5 * a.dt * F
        Y += a.dt * V
        if a.f > 0:
            ph = 2 * np.pi * a.f * it * a.dt
            if a.dipole:
                Y[ant] = X[ant] + d * np.sin(ph) * gz[ant]
                V[ant] = d * 2 * np.pi * a.f * np.cos(ph) * gz[ant]
            else:
                Y[ant] = X[ant] - d * np.sin(ph) * prof[ant]
                V[ant] = -d * 2 * np.pi * a.f * np.cos(ph) * prof[ant]
        F = net.forces(Y)
        if a.k0 > 0:
            F -= a.k0 * net.wrap(Y - X)
        V += 0.5 * a.dt * F
        if it % 5 == 0:
            UV, UL, s = net.strain_energy(Y)
            K = 0.5 * (V**2).sum(1) + 0.5 * a.k0 * (net.wrap(Y - X) ** 2).sum(1)
            tot = UV.sum() + UL.sum() + K.sum()
            ein = UV[rc < R1].sum() + UL[re < R1].sum() + K[rr < R1].sum()
            eout = UV[rc >= R1].sum() + UL[re >= R1].sum() + K[rr >= R1].sum()
            vrad = (V[ring_v] * nr).sum(1)
            vtan = V[ring_v] - vrad[:, None] * nr
            vr = vrad.mean() if not a.dipole else (vrad * nr[:, 2]).mean()
            vtz = vtan[:, 2].mean()
            kr, kt = 0.5 * (vrad**2).mean(), 0.5 * (vtan**2).sum(1).mean()
            lev = int((np.round(s / delta) != 0).sum()) if delta > 0 else 0
            rec.append(
                (
                    it * a.dt,
                    s[core_t].mean(),
                    ein / E0,
                    vr,
                    tot / E0 - 1,
                    lev,
                    eout,
                    vtz,
                    kr,
                    kt,
                )
            )
        if it == 50:
            print(
                f"  {(time.time() - t0) / 50 * steps / 60:.1f} min estimated",
                flush=True,
            )
    R = np.array(rec)
    tt, sc, ein, vr, eo = R[:, 0], R[:, 1], R[:, 2], R[:, 3], R[:, 6]
    arr = tt[np.argmax(np.abs(vr) > 0.1 * np.abs(vr).max())]
    spd = a.ring / arr
    tb = (L - 2 * R1) / (1.15 * spd)
    w = (tt > arr) & (tt < tb)
    sig = vr[w] - vr[w].mean()
    sp = np.abs(np.fft.rfft(sig * np.hanning(len(sig)), 8 * len(sig))) ** 2
    fr = np.fft.rfftfreq(8 * len(sig), tt[1] - tt[0])
    fpk = fr[np.argmax(sp[1:]) + 1]
    fcen = (fr * sp).sum() / sp.sum()
    if a.f > 0 and a.dipole:
        vtz, kr, kt = R[:, 7], R[:, 8], R[:, 9]

        def arrival(x):
            return tt[np.argmax(np.abs(x) > 0.1 * np.abs(x).max())]

        ar, at = arrival(vr), arrival(vtz)
        cr, ct = a.ring / ar, a.ring / at
        tb = (L - 2 * R1) / (1.15 * max(cr, ct))
        wa = (tt > R1 / min(cr, ct) + 2) & (tt < tb)
        P = np.polyfit(tt[wa], eo[wa], 1)[0] if wa.sum() > 3 else np.nan
        wr = (tt > a.ring / min(cr, ct) + 1) & (tt < tb)

        def peak(x):
            y = x[wr] - x[wr].mean()
            q = np.abs(np.fft.rfft(y * np.hanning(len(y)), 8 * len(y))) ** 2
            ff = np.fft.rfftfreq(8 * len(y), tt[1] - tt[0])
            return ff[np.argmax(q[1:]) + 1], y.std()

        pr, sr = peak(vr)
        pt, st = peak(vtz)
        Kr, Kt = kr[wr].mean(), kt[wr].mean()
        line = (
            (np.abs(X[:, 1] - c0[1]) < 1e-9)
            & (np.abs(X[:, 2] - c0[2]) < 1e-9)
            & (X[:, 0] > c0[0] + R1)
            & (X[:, 0] < c0[0] + R1 + 14)
        )
        xs = X[line, 0]
        o = np.argsort(xs)
        xs = xs[o]
        vz_ = V[line, 2][o]
        zc_ = np.where(np.diff(np.sign(vz_)) != 0)[0]
        wl = 2 * np.mean(np.diff(xs[zc_])) if len(zc_) > 1 else np.nan
        if a.k0 > 0:
            print(
                f"tethered cells: own cycle N0 {N0:.1f} ticks (uniform shift, tether only); drive period {1 / (a.f * a.dt):.1f} ticks = {1 / (a.f * a.dt) / N0:.3f} N0; "
                f"across-travel wavelength on the equator line at end {wl:.2f} cube spacings (zero crossings {len(zc_)})",
                flush=True,
            )
        else:
            print(
                f"untethered; drive period {1 / (a.f * a.dt):.1f} ticks; across-travel wavelength on the equator line at end {wl:.2f} cube spacings (zero crossings {len(zc_)})",
                flush=True,
            )
        print(
            f"dipole f {a.f}: displacement {d:.4f}, radiated power {P:.4e} (energy per cycle {P / a.f:.4e}) | ring r {a.ring}: along-travel arrival t {ar:.1f} (speed {cr:.2f}), "
            f"across-travel arrival t {at:.1f} (speed {ct:.2f}); ring motion energy along {Kr:.3e}, across {Kt:.3e} (across share {Kt / (Kr + Kt):.3f}); "
            f"spectrum peak along {pr:.4f} (rms {sr:.2e}), across {pt:.4f} (rms {st:.2e}); window t {wr.argmax() and tt[wr][0]:.1f}-{tb:.1f}; "
            f"cells off rest level max {int(R[:, 5].max())} | {time.time() - t0:.0f}s",
            flush=True,
        )
    elif a.f > 0:
        wa = (tt > R1 / spd + 2) & (tt < tb)
        P = np.polyfit(tt[wa], eo[wa], 1)[0] if wa.sum() > 3 else np.nan
        k0 = np.argmin(np.abs(fr - a.f))
        h2 = sp[np.argmin(np.abs(fr - 2 * a.f))] / sp[k0]
        print(
            f"antenna f {a.f}: displacement {d:.4f}, radiated power {P:.4e} (energy per cycle {P / a.f:.4e}); ring arrival t {arr:.1f} (speed {spd:.2f}), "
            f"ring spectrum peak {fpk:.4f}, 2f/f {h2:.2e}, ring rms {sig.std():.3e}; window t {R1 / spd + 2:.1f}-{tb:.1f}; cells off rest level end {int(R[-1, 5])}, max {int(R[:, 5].max())}; "
            f"total drift n/a (driven) | {time.time() - t0:.0f}s",
            flush=True,
        )
    else:
        for q in (1, 2, 4, 8, 16, 24, 30):
            k = np.argmin(np.abs(tt - q))
            print(
                f"  t {tt[k]:5.1f}: energy within r {R1:.1f} {ein[k]:.4f} of input | core strain {sc[k]:+.4f} | cells off rest level {int(R[k, 5])} | total-1 {R[k, 4]:+.1e}",
                flush=True,
            )
        zc = np.where(np.diff(np.sign(sc - sc[-20:].mean())) != 0)[0]
        per = 2 * np.mean(np.diff(tt[zc[:6]])) if len(zc) > 2 else np.nan
        print(
            f"  ring r {a.ring}: arrival t {arr:.1f} (speed {spd:.2f}); ripple peak frequency {fpk:.4f}, centroid {fcen:.4f}; core period {per:.2f} (zero crossings {len(zc)}); "
            f"remnant energy within r {R1:.1f} {ein[-20:].mean():.4f} (window to t {tb:.1f}) | {time.time() - t0:.0f}s",
            flush=True,
        )
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        np.savez(a.out, rec=R)


if __name__ == "__main__":
    main()
