import argparse
import time

import numpy as np


def d(F, ax, fwd):
    return (np.roll(F, -1, ax) - F) if fwd else (F - np.roll(F, 1, ax))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=float, default=1.0)
    ap.add_argument("--rc", type=float, default=20.0)
    ap.add_argument("--w", type=float, default=2.5)
    ap.add_argument("--K", type=float, default=2.0)
    ap.add_argument("--m", type=float, default=1.0)
    ap.add_argument("--ell", type=int, default=10)
    ap.add_argument("--box", type=float, default=46.0)
    ap.add_argument("--T", type=float, default=3000.0)
    ap.add_argument("--every", type=float, default=250.0)
    ap.add_argument("--tilt", type=float, default=0.0)
    ap.add_argument("--sample", type=float, default=4.0)
    ap.add_argument("--mmax", type=int, default=48)
    ap.add_argument("--out", default="")
    ap.add_argument("--win", type=float, default=300.0)
    ap.add_argument("--rot", type=float, default=0.0)
    ap.add_argument("--omega", type=float, default=0.0)
    a = ap.parse_args()
    t0 = time.time()
    h = a.h
    N = int(round(2 * a.box / h))
    g = (np.arange(N) - N / 2 + 0.5) * h
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    r = np.sqrt(X**2 + Y**2 + Z**2)
    nfun = (
        lambda rr: 1
        + a.K * 0.5 * (1 - np.tanh((rr - a.rc) / a.w))
        + 2 * a.m / np.sqrt(rr**2 + a.rc**2)
    )
    n = nfun(r).astype(np.float32)
    rr = np.linspace(1, a.box, 4000)
    nr = nfun(rr) * rr
    dd = np.diff(nr)
    imax = np.nonzero((dd[:-1] > 0) & (dd[1:] <= 0))[0]
    imin = np.nonzero((dd[:-1] < 0) & (dd[1:] >= 0))[0]
    trap = len(imax) and len(imin)
    redge = rr[imax[0]] if trap else a.rc
    k = a.ell / (nr[imax[0]] if trap else a.rc)
    sig = np.pi / (k * (1 + a.K))
    r0 = redge - sig
    ct, st = np.cos(np.radians(a.tilt)), np.sin(np.radians(a.tilt))
    Xs = (np.arange(N) - N / 2 + 1.0) * h
    Xa, Ya, Za = np.meshgrid(Xs, Xs, g, indexing="ij")
    Ya2, Za2 = ct * Ya - st * Za, st * Ya + ct * Za
    rs = np.sqrt(Xa**2 + Ya2**2 + Za2**2)
    rho = np.sqrt(Xa**2 + Ya2**2)
    psi = (
        np.exp(-0.5 * ((rs - r0) / sig) ** 2)
        * np.exp(-0.5 * (Za2 / sig) ** 2)
        * np.cos(a.ell * np.arctan2(Ya2, Xa))
    ).astype(np.float32)
    Ay, Az = st * psi, ct * psi
    Ex = d(Az, 1, False) - d(Ay, 2, False)
    Ey = -d(Az, 0, False)
    Ez = d(Ay, 0, False)
    Hx, Hy, Hz = (np.zeros_like(psi) for _ in range(3))
    dt = np.float32(0.45 * h)
    if a.rot:
        env_ = np.exp(-0.5 * ((rs - r0) / sig) ** 2) * np.exp(-0.5 * (Za2 / sig) ** 2)
        ps2 = (env_ * np.sin(a.ell * np.arctan2(Ya2, Xa))).astype(np.float32)
        By, Bz = st * ps2, ct * ps2
        Fx = d(Bz, 1, False) - d(By, 2, False)
        Fy = -d(Bz, 0, False)
        Fz = d(By, 0, False)
        om = a.omega or k * 1.15
        cc = np.float32(a.rot / (om * h)) / n
        Hx = -cc * (d(Fz, 1, True) - d(Fy, 2, True))
        Hy = -cc * (d(Fx, 2, True) - d(Fz, 0, True))
        Hz = -cc * (d(Fy, 0, True) - d(Fx, 1, True))
    sp = a.box - 12
    damp = np.exp(-np.clip((r - sp) / 12, 0, 1) ** 2 * 0.08).astype(np.float32)
    inside = r < a.rc + 3 * a.w
    en = lambda: 0.5 * n * (Ex**2 + Ey**2 + Ez**2 + Hx**2 + Hy**2 + Hz**2)

    def en2(Hp):
        return 0.5 * n * (Ex**2 + Ey**2 + Ez**2 + Hx * Hp[0] + Hy * Hp[1] + Hz * Hp[2])

    E0 = en().sum()
    rec = [(0.0, 1.0)]
    dvE = d(Ex, 0, False) + d(Ey, 1, False) + d(Ez, 2, False)
    print(
        f"gallery3d: Yee {N}^3 (h {h}), matched eps = mu = n(r) = 1 + {a.K} (core {a.rc}, edge {a.w}) + 2m/sqrt(r^2+rc^2) (m {a.m}); "
        f"{'n*r peak %.1f at r %.1f, dip %.1f at r %.1f' % (nr[imax[0]], rr[imax[0]], nr[imin[0]], rr[imin[0]]) if trap else 'n*r monotonic (no trap)'}; "
        f"ring mode ell {a.ell} (k {k:.3f}) at r {r0:.1f}, plane tilt {a.tilt} deg; seed div E max {np.abs(dvE).max():.1e}; held = energy in "
        f"r < {a.rc + 3 * a.w:g}",
        flush=True,
    )
    zf = st * Y + ct * Z
    yf = ct * Y - st * Z
    rh = np.sqrt(X**2 + yf**2)
    shell = (np.abs(zf) < 3 * sig) & (rh > r0 - 3 * sig) & (rh < redge + 2 * a.w)
    phi = np.arctan2(yf, X)[shell]
    cp, sp_ = np.cos(phi), np.sin(phi)
    nb = 4 * a.mmax
    bins = ((phi + np.pi) / (2 * np.pi) * nb).astype(np.int64) % nb
    ex_ = np.array([1.0, 0, 0])
    ey_ = np.array([0, ct, -st])
    ez_ = np.array([0, st, ct])

    def cyl(Fx, Fy, Fz):
        fx, fy, fz = Fx[shell], Fy[shell], Fz[shell]
        u = fx * ex_[0] + fy * ex_[1] + fz * ex_[2]
        v = fx * ey_[0] + fy * ey_[1] + fz * ey_[2]
        w = fx * ez_[0] + fy * ez_[1] + fz * ez_[2]
        return (u * cp + v * sp_, -u * sp_ + v * cp, w)

    wn = np.sqrt(n[shell])

    def spec():
        P = np.zeros(a.mmax + 1)
        for F in cyl(Ex, Ey, Ez) + cyl(Hx, Hy, Hz):
            b = np.bincount(bins, weights=wn * F, minlength=nb)
            P += np.abs(np.fft.rfft(b)[: a.mmax + 1]) ** 2
        return P

    P0 = spec()[a.ell]
    npb = 32
    ph = 2 * np.pi * (np.arange(npb) + 0.37) / npb
    rp = r0 + sig / 2
    pos = rp * (np.cos(ph)[:, None] * ex_ + np.sin(ph)[:, None] * ey_)
    ip = tuple(np.clip(np.round(pos / h + N / 2 - 0.5).astype(int), 0, N - 1).T)
    sp_rec, pr = [], []
    es = max(1, int(round(a.sample / dt)))
    steps = int(a.T / dt)
    ev = int(a.every / dt)
    ih = np.float32(1 / h)
    for s in range(steps + 1):
        pr.append(st * Hy[ip] + ct * Hz[ip])
        if s % es == 0:
            sp_rec.append((s * dt, spec() / P0))
        c = dt * ih / n
        if s % ev == 0 and s > 0:
            Hp = (Hx.copy(), Hy.copy(), Hz.copy())
        Hx -= c * (d(Ez, 1, True) - d(Ey, 2, True))
        Hy -= c * (d(Ex, 2, True) - d(Ez, 0, True))
        Hz -= c * (d(Ey, 0, True) - d(Ex, 1, True))
        if s % ev == 0 and s > 0:
            e = en2(Hp)
            held = e[inside].sum() / E0
            rec.append((s * dt, held))
            ein = e[inside]
            cz = np.abs(zf[inside]) / np.maximum(r[inside], 1e-9)
            cb = np.minimum((cz * 5).astype(int), 4)
            rin = r[inside] < redge + a.w
            for nm, sel in (("r<edge+w", rin), ("edge+w<r", ~rin)):
                hb = np.bincount(cb[sel], weights=ein[sel], minlength=5) / E0
                print(
                    f"    {nm:9s} share {hb.sum():.3f} by |cos polar| 0-.2-.4-.6-.8-1: "
                    + " ".join(f"{x:.3f}" for x in hb),
                    flush=True,
                )
            print(
                f"  t {s * dt:6.0f}: held {held:.5f} | total {e.sum() / E0:.5f} | {time.time() - t0:.0f}s",
                flush=True,
            )
        Ex += c * (d(Hz, 1, False) - d(Hy, 2, False))
        Ey += c * (d(Hx, 2, False) - d(Hz, 0, False))
        Ez += c * (d(Hy, 0, False) - d(Hx, 1, False))
        for F in (Ex, Ey, Ez, Hx, Hy, Hz):
            F *= damp
    tt = np.array([x[0] for x in rec])
    hh = np.array([x[1] for x in rec])
    late = tt >= tt[-1] / 2
    if (hh[late] > 0).all():
        sl = np.polyfit(tt[late], np.log(hh[late]), 1)[0]
        print(f"  late leak rate {-sl:.3e} per unit time")
    ts = np.array([x[0] for x in sp_rec])
    S = np.array([x[1] for x in sp_rec])
    Pl = S[:, a.ell]
    tot = S.sum(1)
    for q in (0.25, 0.5):
        m_ = ts >= ts[-1] * q
        sl = np.polyfit(ts[m_], np.log(Pl[m_]), 1)[0]
        print(
            f"  mode ell {a.ell}: leak rate (t >= {q * ts[-1]:.0f}) {-sl:.3e} per unit time"
        )
    for tq in (ts[-1] / 4, ts[-1] / 2, ts[-1]):
        j = np.argmin(np.abs(ts - tq))
        top = np.argsort(S[j])[::-1][:4]
        print(
            f"  t {ts[j]:6.0f}: mode share {Pl[j]:.4f} of start | of shell sum {Pl[j] / tot[j]:.3f} | top m {list(top)}"
        )
    pr = np.array(pr)
    cm = (pr * np.exp(-1j * a.ell * ph)[None, :]).sum(1)
    Fc = np.abs(np.fft.fft(cm * np.hanning(len(cm)))) ** 2
    fr = np.fft.fftfreq(len(cm), dt)
    print(
        f"  ring m={a.ell} power at +freq / -freq: {Fc[fr > 0].sum() / Fc[fr < 0].sum():.3f} (standing = 1)"
    )
    for i0 in (0, len(cm) // 2):
        x = cm[i0 : i0 + len(cm) // 2]
        F2 = np.abs(np.fft.fft(x * np.hanning(len(x)))) ** 2
        f2 = np.fft.fftfreq(len(x), dt)
        print(
            f"    half {i0 // (len(cm) // 2)}: +/- {F2[f2 > 0].sum() / F2[f2 < 0].sum():.3f}"
        )
    f = np.fft.rfftfreq(len(pr), dt) * 2 * np.pi
    A = (np.abs(np.fft.rfft(pr * np.hanning(len(pr))[:, None], axis=0)) ** 2).sum(1)
    j = np.argmax(A[1:]) + 1
    om = f[j]
    print(f"  probe omega {om:.4f} (ell/(n r)max {k:.4f}), resolution {f[1]:.1e}")
    W = int(round(a.win / dt))
    st_ = np.arange(0, len(pr) - W, W // 2)
    tw = (st_ + W / 2) * dt
    hw = np.hanning(W)
    ph_ = np.exp(-1j * om * np.arange(W) * dt)
    env = np.array(
        [
            (np.abs(((pr[i : i + W] * hw[:, None]) * ph_[:, None]).sum(0)) ** 2).sum()
            for i in st_
        ]
    )
    env = env / env[0]
    for q in (0.25, 0.5):
        m_ = tw >= tw[-1] * q
        sl = np.polyfit(tw[m_], np.log(env[m_]), 1)[0]
        print(
            f"  line at omega: leak rate (t >= {q * tw[-1]:.0f}) {-sl:.3e} per unit time"
        )
    print(
        "  line envelope: "
        + " ".join(
            f"{t_:.0f}:{e_:.3f}"
            for t_, e_ in list(zip(tw, env))[:: max(1, len(tw) // 12)]
        )
    )
    if a.out:
        np.savez(
            a.out,
            t=ts,
            S=S,
            probe=pr,
            dt=dt,
            ell=a.ell,
            k=k,
            held=np.array(rec),
            tw=tw,
            env=env,
        )


if __name__ == "__main__":
    main()
