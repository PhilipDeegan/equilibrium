import argparse
import time
from types import SimpleNamespace

import numpy as np
import scf
from qnm import resonances
from scipy.ndimage import gaussian_filter

ZABS = 6.66e-4


def radial_seed(a):
    s = SimpleNamespace(
        ell=a.ell,
        K0=a.K0,
        rc=a.rc,
        w=4.0,
        A=a.A,
        s=2.0,
        mix=0.3,
        it=a.scf_it,
        fade=20,
        R0=300.0,
        dr=0.2,
        target=a.ell / (4 * a.rc),
        nmax=a.cap,
        rsel=180.0,
    )
    r = np.arange(s.dr, s.R0 + 100, s.dr)
    if a.seed == "scf":
        x, h = scf.run(s, 0, a.K0, a.A, ZABS)
        dn = a.cap * np.tanh(a.A * scf.smooth(x["rho"], s.dr, s.s) / ZABS / a.cap)
        tab = 1 + dn
        bgk = 0.0
    else:
        tab = 1 + scf.bg(r, a.K0, a.rc, 4.0)
        bgk = a.K0
    n = lambda q: np.interp(q, r, tab)
    res = resonances(
        n,
        a.ell,
        s.R0,
        s.R0 + 100,
        s.dr,
        target=s.target if a.seed != "scf" else x["om"],
        k=12,
        vec=True,
    )
    c = sorted(
        [
            q
            for q in res
            if q["rms"] < 1.5 * 180
            and q["gam"] > -1e-9
            and q["rms"] < 2 * max(a.rc, 60)
        ],
        key=lambda q: q["om"],
    )
    j = 0 if a.seed == "scf" else a.state
    st = c[j] if a.seed != "scf" else min(c, key=lambda q: abs(q["om"] - x["om"]))
    return r, tab, st, bgk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", default="scf")
    ap.add_argument("--state", type=int, default=0)
    ap.add_argument("--ell", type=int, default=11)
    ap.add_argument("--A", type=float, default=12.0)
    ap.add_argument("--cap", type=float, default=12.0)
    ap.add_argument("--K0", type=float, default=3.0)
    ap.add_argument("--rc", type=float, default=60.0)
    ap.add_argument("--scf_it", type=int, default=1500)
    ap.add_argument("--h", type=float, default=1.0)
    ap.add_argument("--box", type=float, default=150.0)
    ap.add_argument("--T", type=float, default=40000.0)
    ap.add_argument("--tau", type=float, default=3000.0)
    ap.add_argument("--fade", type=float, default=5000.0)
    ap.add_argument("--live", type=int, default=1)
    ap.add_argument("--every", type=float, default=2000.0)
    a = ap.parse_args()
    t0 = time.time()
    rr, tab, st, bgk = radial_seed(a)
    om = st["om"]
    h = a.h
    N = int(round(2 * a.box / h))
    g = (np.arange(N) - N / 2 + 0.5) * h
    X, Y = np.meshgrid(g, g, indexing="ij")
    R = np.hypot(X, Y)
    P = np.arctan2(Y, X)
    n0 = np.interp(R, rr, tab)
    bg0 = scf.bg(R, bgk, a.rc, 4.0) if bgk else np.zeros_like(R)
    dn = n0 - 1 - bg0
    f = np.interp(R, rr, st["u"].real)
    f = f / np.abs(f).max()
    Ez = f * np.cos(a.ell * P)
    gs = f * np.sin(a.ell * P)
    nn = n0
    Hx = (np.roll(gs, -1, 1) - gs) / h / (om * nn)
    Hy = -(np.roll(gs, -1, 0) - gs) / h / (om * nn)
    dt = 0.5 * h
    sp = a.box - 25
    damp = np.exp(-np.clip((R - sp) / 25, 0, 1) ** 2 * 0.05)
    en = lambda n: 0.5 * n * (Ez**2 + Hx**2 + Hy**2)
    E0 = (en(nn) * h * h).sum()
    rho_i = 2 * np.pi * en(nn) / E0
    ib0 = np.minimum((R / h).astype(int), N).ravel()
    rad = np.bincount(ib0, weights=rho_i.ravel(), minlength=N + 1) / np.maximum(
        np.bincount(ib0, minlength=N + 1), 1
    )
    rho_avg = rad[ib0].reshape(R.shape)
    print(
        f"live2d: seed {a.seed} state {a.state} ell {a.ell} A {a.A} cap {a.cap} (radial seed omega {om:.4f}, rms {st['rms']:.1f}); "
        f"imposed K0 {bgk} rc {a.rc} fade {a.fade}; response {'LIVE' if a.live else 'frozen'} tau {a.tau}; grid {N}^2 h {h}",
        flush=True,
    )
    steps = int(a.T / dt)
    ev = int(a.every / dt)
    upd = 20
    probe = []
    ip = (np.argmin(np.abs(g - st["rms"])), N // 2)
    for s in range(steps + 1):
        t = s * dt
        if s % upd == 0:
            e = en(nn)
            rho = 2 * np.pi * e / E0
            rho_avg += (rho - rho_avg) * min(1.0, upd * dt / a.tau)
            if a.live:
                tgt = a.cap * np.tanh(
                    a.A * gaussian_filter(rho_avg, 2.0 / h) / ZABS / a.cap
                )
                dn = tgt
            fb = max(0.0, 1 - t / a.fade) if a.fade > 0 else 1.0
            nn = 1 + fb * bg0 + dn
        if s % ev == 0:
            e = en(nn) * h * h
            tot = e.sum()
            w = e / tot
            rms = np.sqrt((w * R**2).sum())
            ib = np.minimum((R / h).astype(int), N).ravel()
            prof = np.bincount(
                ib, weights=np.broadcast_to(dn, R.shape).ravel(), minlength=N + 1
            )
            cnt = np.bincount(ib, minlength=N + 1)
            pr = prof / np.maximum(cnt, 1)
            print(
                f"  t {t:7.0f}: energy {tot / E0:.4f} | rms {rms:6.1f} | dn ring peak {pr.max():5.2f} at r {np.argmax(pr) * h:6.1f} | azim. spread of dn "
                f"{(dn[np.abs(R - np.argmax(pr) * h) < h]).std():.3f} | {time.time() - t0:.0f}s",
                flush=True,
            )
        Hx -= dt / nn * (np.roll(Ez, -1, 1) - Ez) / h
        Hy += dt / nn * (np.roll(Ez, -1, 0) - Ez) / h
        Ez += dt / nn * ((Hy - np.roll(Hy, 1, 0)) - (Hx - np.roll(Hx, 1, 1))) / h
        Ez *= damp
        Hx *= damp
        Hy *= damp
        probe.append(Ez[ip])
    pr_ = np.array(probe[len(probe) // 2 :])
    S = np.abs(np.fft.rfft(pr_ * np.hanning(len(pr_)))) ** 2
    fr = 2 * np.pi * np.fft.rfftfreq(len(pr_), dt)
    print(f"  probe omega (2nd half) {fr[np.argmax(S[1:]) + 1]:.4f} vs radial {om:.4f}")


if __name__ == "__main__":
    main()
