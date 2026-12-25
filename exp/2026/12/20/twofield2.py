import argparse

import numpy as np
from ehlat import curl, curlT
from remain import rnd
from twofield import Pair, energy_profile

M = 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Lx", type=int, default=3072)
    ap.add_argument("--kap", type=float, default=0.1)
    ap.add_argument("--NF", type=int, default=10**12)
    ap.add_argument("--amp", type=float, default=20000.0)
    ap.add_argument("--lam", type=float, default=32.0)
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--rF", type=int, default=2)
    a = ap.parse_args()
    sh = (a.Lx, 2, 2)
    L = Pair(sh, 10**12, 1)
    F = Pair(sh, a.NF, a.rF)
    kM = int(round(a.kap * M))
    fM = M // a.rF
    xs, xp = 200, 2400
    w = 2 * np.pi / a.lam * 0.5 * 0.99
    x = np.arange(a.Lx)
    sig = np.zeros(a.Lx)
    sig[x < 120] = 0.05 * ((120 - x[x < 120]) / 120) ** 2
    r = x > a.Lx - 300
    sig[r] = 0.05 * ((x[r] - (a.Lx - 300)) / 300) ** 2
    sig3 = sig[:, None, None]
    print(
        f"twofield2: light (speed .5) + finer field (speed {0.5 / a.rF:.3f} alone, ceiling N {a.NF}) on the same cells, coupled "
        f"symmetrically through circulation (C_L += [curl p_L + k curl p_F]/2, C_F += [k curl p_L + curl p_F/r]/2, pushes by the "
        f"transpose; conserves the joint energy unrounded), k {a.kap}. Driven plane at {xs}, probe {xp}; sponges at both ends.",
        flush=True,
    )
    win = []
    for t in range(1, a.n + 1):
        kz = int(round(a.amp * np.sin(w * t) * min(1.0, t / 100) / 2))
        L.np_[1][xs] += kz
        L.nm[1][xs] -= kz
        gL, gF = curlT(L.C), curlT(F.C)
        for d in range(3):
            k, L.Rp[d] = rnd(-(M * gL[d] + kM * gF[d]), 4 * M, "carry", L.Rp[d])
            L.move(d, k, False)
            k, F.Rp[d] = rnd(-(kM * gL[d] + fM * gF[d]), 4 * M, "carry", F.Rp[d])
            kc = np.clip(k, -F.np_[d], F.nm[d])
            F.Rp[d] = F.Rp[d] + 4 * M * (k - kc)
            F.np_[d] = F.np_[d] + kc
            F.nm[d] = F.nm[d] - kc
        cL, cF = curl(L.push()), curl(F.push())
        for d in range(3):
            q, L.Rc[d] = rnd(M * cL[d] + kM * cF[d], 2 * M, "carry", L.Rc[d])
            L.C[d] = L.C[d] + q
            q, F.Rc[d] = rnd(kM * cL[d] + fM * cF[d], 2 * M, "carry", F.Rc[d])
            F.C[d] = F.C[d] + q
        for P in (L, F):
            pp = P.push()
            for d in range(3):
                kk = np.rint(-sig3 * pp[d] / 2).astype(np.int64)
                P.np_[d] = P.np_[d] + kk
                P.nm[d] = P.nm[d] - kk
                P.C[d] = P.C[d] - np.rint(sig3 * P.C[d]).astype(np.int64)
        win.append(float(L.push()[1][xp].mean()) ** 2)
        if t % 1200 == 0:
            eF = energy_profile(F)
            eL = energy_profile(L)
            seg = lambda e, lo, hi: e[lo:hi].sum()
            pw = np.mean(win[-200:]) / (a.amp / 2) ** 2
            fmax = max(int(np.abs(F.push()[d]).max()) for d in range(3))
            prof = " ".join(
                f"{seg(eL, s0, s0 + 200) / max(seg(eL, 300, 500), 1):.2f}/{seg(eF, s0, s0 + 200) / max(seg(eL, 300, 500), 1):.2f}"
                for s0 in range(300, 2700, 300)
            )
            print(
                f"  t {t}: probe light power {pw:.4f}; light/finer energy per 200-site segment from x 300 (relative to light "
                f"at 300-500): {prof}; finer peak/ceiling {fmax / (2 * a.NF):.2e}",
                flush=True,
            )


if __name__ == "__main__":
    main()
