import argparse

import numpy as np
from kelvinpair import WSTAR
from kelvintok import KPair, rdiv

M = 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int, default=1536)
    ap.add_argument("--kap", type=float, default=0.1)
    ap.add_argument("--NF", type=int, default=10**12)
    ap.add_argument("--amp", type=float, default=20000.0)
    ap.add_argument("--lam", type=float, default=32.0)
    ap.add_argument("--n", type=int, default=30000)
    ap.add_argument("--rF", type=int, default=2)
    a = ap.parse_args()
    n = (a.nx, 1, 1)
    L, F = KPair(n, "carry"), KPair(n, "carry")
    kM, fM = int(round(a.kap * M)), M // a.rF
    i_s, i_p = 100, 1200
    c, dt = 0.70711, 0.5
    w = c * 2 * np.pi / a.lam * dt
    X = [2 * np.arange(a.nx) + s for s in range(2)]
    sig = []
    for s in range(2):
        x = X[s].astype(float)
        sg = np.zeros(a.nx)
        lo = x < 120
        sg[lo] = 0.05 * ((120 - x[lo]) / 120) ** 2
        hi = x > 2 * a.nx - 300
        sg[hi] = 0.05 * ((x[hi] - (2 * a.nx - 300)) / 300) ** 2
        sig.append(sg[None, :, None, None])
    print(
        f"ktwo: Kelvin lattice, light + finer field (speed {c / a.rF:.3f} alone, ceiling N {a.NF}, demand kept), symmetric "
        f"circulation coupling k {a.kap}; driven y-square links at x {X[0][i_s]}, probe at x {X[0][i_p]}; probe light power "
        f"(push^2 on the y-square link, window of 400 steps, relative to the drive amplitude^2/4)",
        flush=True,
    )
    win = []
    lim = 2 * a.NF
    for t in range(1, a.n + 1):
        kz = 2 * int(round(a.amp * np.sin(w * t) * min(1.0, t / 100) / 2))
        for s in range(2):
            L.p[s][5][i_s] += kz
        cL, cF = L.curl(L.p), F.curl(F.p)
        for s in range(2):
            q, L.Rc[s] = rdiv(-(M * cL[s] + kM * cF[s]), 2 * M, "carry", L.Rc[s])
            L.C[s] = L.C[s] + q
            q, F.Rc[s] = rdiv(-(kM * cL[s] + fM * cF[s]), 2 * M, "carry", F.Rc[s])
            F.C[s] = F.C[s] + q
        gL, gF = L.curlT(L.C), L.curlT(F.C)
        for s in range(2):
            for i in range(7):
                den = int(4 * WSTAR[i] * M)
                k, L.Rp[s][i] = rdiv(
                    M * gL[s][i] + kM * gF[s][i], den, "carry", L.Rp[s][i]
                )
                L.p[s][i] = L.p[s][i] + 2 * k
                k, F.Rp[s][i] = rdiv(
                    kM * gL[s][i] + fM * gF[s][i], den, "carry", F.Rp[s][i]
                )
                kc = np.clip(k, (-lim - F.p[s][i]) // 2, (lim - F.p[s][i]) // 2)
                F.Rp[s][i] = F.Rp[s][i] + den * (k - kc)
                F.p[s][i] = F.p[s][i] + 2 * kc
        for P in (L, F):
            for s in range(2):
                P.p[s] = P.p[s] - 2 * np.rint(sig[s] * P.p[s] / 2).astype(np.int64)
                P.C[s] = P.C[s] - np.rint(sig[s] * P.C[s]).astype(np.int64)
        win.append(0.5 * sum(float(L.p[s][5][i_p].mean()) ** 2 for s in range(2)))
        if t % 2000 == 0:
            pw = np.mean(win[-400:]) / (a.amp / 2) ** 2
            eF = sum(float((F.p[s].astype(float) ** 2).sum()) for s in range(2))
            eL = sum(float((L.p[s].astype(float) ** 2).sum()) for s in range(2))
            fmax = max(int(np.abs(F.p[s]).max()) for s in range(2))
            print(
                f"  t {t}: probe light power {pw:.4f}; finer/light push energy {eF / max(eL, 1):.3f}; finer peak/ceiling "
                f"{fmax / lim:.2e}",
                flush=True,
            )


if __name__ == "__main__":
    main()
