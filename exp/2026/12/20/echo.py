import argparse

import numpy as np
from ehlat import curl, curlT


def plane_packet(Lx, lam, sig, xc, amp, dt):
    x = np.arange(Lx)
    k0 = 2 * np.pi / lam
    f = np.exp(-((x - xc) ** 2) / (2 * sig**2)) * np.cos(k0 * x)
    k = 2 * np.pi * np.fft.fftfreq(Lx)
    F = 2 * np.fft.fft(f) * (k > 0)
    om = 2 * np.arcsin(np.minimum(dt * np.abs(np.sin(k / 2)), 1.0)) / dt
    a0 = np.real(np.fft.ifft(F))
    am = np.real(np.fft.ifft(F * np.exp(1j * om * dt)))
    vm = (a0 - am) / dt
    sc = amp / np.abs(vm).max()
    return a0 * sc, vm * sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Lx", type=int, default=256)
    ap.add_argument("--Lt", type=int, default=8)
    ap.add_argument("--lam", type=float, default=8.0)
    ap.add_argument("--sig", type=float, default=8.0)
    ap.add_argument("--dt", type=float, default=0.4)
    ap.add_argument("--xs", type=int, default=150)
    ap.add_argument("--x1", type=float, default=110.0)
    ap.add_argument("--gap", type=float, default=50.0)
    ap.add_argument("--a1", type=float, default=0.1)
    ap.add_argument("--a2", type=float, default=0.2)
    ap.add_argument("--kap", type=float, default=0.5)
    ap.add_argument("--spread", type=float, default=0.1)
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--T", type=float, default=200.0)
    ap.add_argument("--only", type=int, default=0)
    ap.add_argument("--tag", default="e")
    a = ap.parse_args()
    Lx, Lt, dt = a.Lx, a.Lt, a.dt
    sh = (Lx, Lt, Lt)
    k0 = 2 * np.pi / a.lam
    om0 = 2 * np.arcsin(dt * np.sin(k0 / 2)) / dt
    vg = np.cos(k0 / 2) / np.sqrt(1 - (dt * np.sin(k0 / 2)) ** 2)
    a0 = np.zeros(Lx)
    v0 = np.zeros(Lx)
    if a.only != 2:
        p, q = plane_packet(Lx, a.lam, a.sig, a.x1, a.a1, dt)
        a0 += p
        v0 += q
    if a.only != 1:
        p, q = plane_packet(Lx, a.lam, a.sig, a.x1 - a.gap, a.a2, dt)
        a0 += p
        v0 += q
    A = [np.zeros(sh), np.zeros(sh), np.broadcast_to(a0[:, None, None], sh).copy()]
    v = [np.zeros(sh), np.zeros(sh), np.broadcast_to(v0[:, None, None], sh).copy()]
    n = Lt * Lt
    u = np.linspace(-1, 1, n)
    rng = np.random.default_rng(1)
    rng.shuffle(u)
    omj = om0 * (1 + a.spread * u)
    q = np.zeros(n)
    qd = np.zeros(n)
    x = np.arange(Lx)
    sw = 20
    damp = np.where(x < sw, (sw - x) / sw, 0.0) + np.where(
        x > Lx - 1 - sw, (x - (Lx - 1 - sw)) / sw, 0.0
    )
    damp = (0.3 * damp**2)[:, None, None]
    fac = np.exp(-damp * dt)
    kap = a.kap
    c2 = dt * dt * kap * kap / 4
    nsteps = int(a.T / dt)
    t1 = (a.xs - a.x1) / vg
    t2 = t1 + a.gap / vg
    print(
        f"echo: sheet of {n} receivers (one bond each, resonance spread +/-{a.spread:.0%}, anharmonic beta {a.beta}, coupling "
        f"{kap}) at x {a.xs}; plane packets lambda {a.lam}, amplitudes {a.a1} then {a.a2}, gap {a.gap} (pulse 1 at the sheet "
        f"~{t1:.0f}, pulse 2 ~{t2:.0f}, echo expected ~{t2 + (t2 - t1):.0f}); group speed {vg:.3f}",
        flush=True,
    )
    P = np.zeros(nsteps)
    for s in range(nsteps):
        C = curlT(curl(A))
        ve = v[2][a.xs].reshape(-1).copy()
        ce = C[2][a.xs].reshape(-1)
        F = omj**2 * q + a.beta * q**3
        qn = (qd * (1 - c2) + dt * (-F - kap * (ve - 0.5 * dt * ce))) / (1 + c2)
        qm = 0.5 * (qn + qd)
        qd = qn
        for d in range(3):
            v[d] -= dt * C[d]
            v[d] *= fac
        v[2][a.xs] += (dt * kap * qm).reshape(Lt, Lt)
        for d in range(3):
            A[d] += dt * v[d]
        q += dt * qd
        P[s] = qd.mean()
    t = np.arange(nsteps) * dt
    win = int(round(2 * np.pi / om0 / dt))
    env = np.sqrt(np.convolve(P**2, np.ones(win) / win, mode="same") * 2)

    def peak(lo, hi):
        m = (t >= lo) & (t < hi)
        return env[m].max() if m.any() else 0.0

    w = 0.5 * (t2 - t1)
    fid = peak(t1 - 10, t1 + 15)
    late1 = peak(t1 + w - 5, t1 + w + 5)
    p2 = peak(t2 - 10, t2 + 15)
    te = t2 + (t2 - t1)
    ech = peak(te - w / 2, te + w / 2)
    after = peak(te + w / 2, te + w)
    print(
        f"  coherent sheet response (mean receiver rate, envelope): after pulse 1 {fid:.3e}, half-way to pulse 2 {late1:.3e}, "
        f"after pulse 2 {p2:.3e}, at the echo time {ech:.3e}, after it {after:.3e}; echo / pulse-1 response {ech / fid:.3e}",
        flush=True,
    )
    step = int(round(10 / dt))
    print(
        "  envelope every 10: "
        + " ".join(f"{env[i]:.1e}" for i in range(0, nsteps, step)),
        flush=True,
    )
    np.savez(
        f"runs/echo/{a.tag}_b{a.beta}_o{a.only}.npz", P=P, t1=t1, t2=t2, om0=om0, dt=dt
    )


if __name__ == "__main__":
    main()
