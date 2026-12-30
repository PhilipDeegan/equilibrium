import argparse

import numpy as np
from pairq import PairQ


def run(w, K, exact, D, Lt):
    Lx = int(2 * D + 12 * w)
    sh = (Lx, Lt, Lt)
    x = np.arange(Lx)
    x0 = Lx / 2
    g = lambda c: np.exp(-((x - c) ** 2) / (2 * w**2))
    P = PairQ(10**9, sh, 2, exact)
    add = K * g(x0)[:, None, None] * np.ones(sh)
    P.C[2] = P.C[2] + (add if exact else np.rint(add).astype(np.int64))
    n = int(round(2 * D))
    for _ in range(n):
        P.step()
    c = P.C[2].mean(axis=(1, 2)).astype(float)

    def err(sh_):
        ref = K / 2 * (g(x0 - 0.5 * n - sh_) + g(x0 + 0.5 * n + sh_))
        return np.sqrt(((c - ref) ** 2).sum() / (ref**2).sum())

    lo, hi = -1.0, 1.0
    for _ in range(4):
        ss = np.linspace(lo, hi, 41)
        es = [err(v) for v in ss]
        i = int(np.argmin(es))
        lo, hi = ss[max(i - 1, 0)], ss[min(i + 1, 40)]
    return err(0.0), es[i], ss[i], n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", default="4,8,16,32,64,128")
    ap.add_argument("--travel", type=float, default=20.0)
    ap.add_argument("--Ks", default="1000,100000")
    ap.add_argument("--Lt", type=int, default=2)
    a = ap.parse_args()
    ws = [int(v) for v in a.ws.split(",")]
    Ks = [int(v) for v in a.Ks.split(",")]
    print(
        f"resol: same pulse (Gaussian width w sites) travels {a.travel} widths; error = rms(pattern - exact continuum split) / "
        f"rms(exact), after removing a constant position offset (fitted; reported); doubling resolution = doubling w (and steps); order = log2(error ratio)",
        flush=True,
    )
    cols = [("unrounded", None)] + [(f"integer K {K}", K) for K in Ks]
    prev = {}
    for w in ws:
        out = []
        for name, K in cols:
            e0, e, off, n = run(w, K or 1000, K is None, a.travel * w, a.Lt)
            o = (
                f" (x{prev[name] / e:.2f}, order {np.log2(prev[name] / e):.2f})"
                if name in prev
                else ""
            )
            prev[name] = e
            out.append(f"{name}: shape {e:.2e}{o}, offset {off:+.3f}")
        print(f"  w {w} ({n} steps): " + " | ".join(out), flush=True)


if __name__ == "__main__":
    main()
