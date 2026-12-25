import argparse

import numpy as np


def run(
    lam,
    sig,
    N,
    alpha,
    th,
    cap,
    tau=1.0,
    D=None,
    hold=4000,
    single=False,
    nx=None,
    sw=0,
    snap=None,
):
    sg = sig * lam
    D = D or int(4 * sg) + 10
    steps = 2 * D + hold
    nx = nx or 2 * (D + steps) + 200
    x = np.arange(nx) - nx // 2
    k = 2 * np.pi / lam
    env = lambda x0: np.exp(-0.5 * ((x - x0) / sg) ** 2)
    oR = env(-D) * np.exp(1j * k * x)
    oR *= np.sqrt(N / (abs(oR) ** 2).sum())
    oL = np.zeros(nx, complex) if single else env(D) * np.exp(-1j * k * x)
    if not single:
        oL *= np.sqrt(N / (abs(oL) ** 2).sum())
    s = np.zeros(nx, complex)
    Dav = np.zeros(nx)
    y = np.zeros(nx)
    E0 = (abs(oR) ** 2 + abs(oL) ** 2).sum()
    out = []
    for t in range(steps):
        aL = np.roll(oR, 1)
        aR = np.roll(oL, -1)
        e = abs(aL) ** 2 + abs(aR) ** 2 + abs(s) ** 2
        Dn = abs(aL) ** 2 + abs(aR) ** 2 - np.abs(abs(aL) ** 2 - abs(aR) ** 2)
        if sw:
            Dn = np.convolve(Dn, np.ones(2 * sw + 1) / (2 * sw + 1), mode="same")
        Dav = Dn if tau <= 1 else Dav + (Dn - Dav) / tau
        n2 = 1 + np.minimum(cap, alpha * (np.maximum(0.0, Dav - th) + abs(s) ** 2))
        y = 2 * (n2 - 1)
        ry = np.sqrt(y)
        V = 2 * (aL + aR + ry * s) / (2 + y)
        oR, oL, s = V - aR, V - aL, ry * V - s
        if snap and t in snap:
            out.append((t, n2.copy(), e.copy()))
    tot = (abs(oR) ** 2 + abs(oL) ** 2 + abs(s) ** 2).sum()
    W = int(3 * sg) + 5
    m = np.abs(x) < W
    held = (abs(oR[m]) ** 2 + abs(oL[m]) ** 2 + abs(s[m]) ** 2).sum() / tot
    rest = (abs(s[m]) ** 2).sum() / max(
        (abs(oR[m]) ** 2 + abs(oL[m]) ** 2 + abs(s[m]) ** 2).sum(), 1e-300
    )
    return dict(
        norm=tot / E0, held=held, rest=rest, nmax=np.sqrt(n2.max()), snaps=out, x=x
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lams", default="8,32")
    ap.add_argument("--sig", type=float, default=3.0)
    ap.add_argument("--Ns", default="1,4,16,64")
    ap.add_argument("--alpha", type=float, default=200.0)
    ap.add_argument("--th", type=float, default=0.002)
    ap.add_argument("--cap", type=float, default=15.0)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--sw", type=int, default=0)
    ap.add_argument("--hold", type=int, default=4000)
    a = ap.parse_args()
    print(
        f"rest1d: TLM walk with a resting stub (index n^2 = 1 + y/2), lossless for any y; y from balanced content D = e - |aL^2 - aR^2| "
        f"(moving balanced share, zero for one-directional; resting stub content always counts, no threshold), averaged tau {a.tau}, smoothed +-{a.sw}; n^2 = 1 + min(cap {a.cap}, alpha {a.alpha} (D - th {a.th})+); "
        f"held = share within 3 sigma of the meeting point {a.hold} ticks after the packets would have left; rest = stub share there"
    )
    for lam in map(int, a.lams.split(",")):
        for N in map(float, a.Ns.split(",")):
            s1 = run(
                lam,
                a.sig,
                N,
                a.alpha,
                a.th,
                a.cap,
                a.tau,
                hold=a.hold,
                single=True,
                sw=a.sw,
            )
            s2 = run(lam, a.sig, N, a.alpha, a.th, a.cap, a.tau, hold=a.hold, sw=a.sw)
            print(
                f"  lam {lam:3d} N {N:5g}: single held {s1['held']:.3f} (n max {s1['nmax']:.2f}) | head-on held {s2['held']:.3f} rest {s2['rest']:.3f} "
                f"n max {s2['nmax']:.2f} | energy {s2['norm']:.12f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
