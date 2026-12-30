import argparse

import numpy as np


def run(
    lam, sig, N, alpha, th, zmax, tau=0.0, D=None, hold=None, single=False, nx=None
):
    sg = sig * lam
    D = D or int(4 * sg) + 10
    hold = hold if hold is not None else int(6 * sg) + 4 * D
    steps = 2 * D + hold
    nx = nx or 2 * (D + steps) + 200
    x = np.arange(nx) - nx // 2
    k = 2 * np.pi / lam
    env = lambda x0: np.exp(-0.5 * ((x - x0) / sg) ** 2)
    L = env(-D) * np.exp(1j * k * x)
    L *= np.sqrt(N / (abs(L) ** 2).sum())
    R = np.zeros_like(L) if single else env(D) * np.exp(-1j * k * x)
    if not single:
        R *= np.sqrt(N / (abs(R) ** 2).sum())
    q_avg = np.zeros(nx)
    zeta = np.zeros(nx)
    peakz = 0.0
    for s in range(steps):
        q = (L * np.conj(R)).real
        q_avg = q if tau <= 1 else q_avg + (q - q_avg) / tau
        drive = np.sign(q_avg) * np.maximum(0.0, np.abs(q_avg) - th)
        zeta = np.clip(-alpha * drive, -zmax, zmax)
        peakz = max(peakz, np.abs(zeta).max())
        thv = np.zeros(nx)
        thv[1:-1] = np.abs(zeta[2:] - zeta[:-2]) / 4
        c, sn = np.cos(thv), np.sin(thv)
        Lh = np.roll(L, 1)
        Rh = np.roll(R, -1)
        L, R = c * Lh + 1j * sn * Rh, 1j * sn * Lh + c * Rh
    tot = (abs(L) ** 2 + abs(R) ** 2).sum()
    W = int(3 * sg) + 5
    m = np.abs(x) < W
    cen = (abs(L[m]) ** 2 + abs(R[m]) ** 2).sum() / tot
    bal = ((abs(L[m]) ** 2).sum() - (abs(R[m]) ** 2).sum()) / max(
        (abs(L[m]) ** 2 + abs(R[m]) ** 2).sum(), 1e-300
    )
    return dict(
        norm=tot / (N * (1 if single else 2)), held=cen, flow=bal, peakz=peakz, t=steps
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lams", default="4,8,16,32,64")
    ap.add_argument("--sig", type=float, default=3.0)
    ap.add_argument("--Ns", default="1,4,16,64")
    ap.add_argument("--alpha", type=float, default=200.0)
    ap.add_argument("--th", type=float, default=0.002)
    ap.add_argument("--zmax", type=float, default=2.0)
    ap.add_argument("--tau", type=float, default=0.0)
    a = ap.parse_args()
    print(
        f"headon1d: two counter-moving packets (sigma {a.sig} wavelengths, norm N each); cell size from turning share Re(L R*), "
        f"averaged tau {a.tau}, activation threshold {a.th}, zeta = -alpha drive (alpha {a.alpha}), floor |zeta| <= {a.zmax}; coupling "
        f"theta = |grad zeta|/2. held = share within 3 sigma of the meeting point after the packets would have left; flow = (L-R)/(L+R) there"
    )
    for lam in map(int, a.lams.split(",")):
        for N in map(float, a.Ns.split(",")):
            s1 = run(lam, a.sig, N, a.alpha, a.th, a.zmax, a.tau, single=True)
            s2 = run(lam, a.sig, N, a.alpha, a.th, a.zmax, a.tau)
            print(
                f"  lam {lam:3d} N {N:5g}: single held {s1['held']:.3f} | head-on held {s2['held']:.3f} flow {s2['flow']:+.3f} "
                f"peak |zeta| {s2['peakz']:.2f} norm {s2['norm']:.6f} (t {s2['t']})",
                flush=True,
            )


if __name__ == "__main__":
    main()
