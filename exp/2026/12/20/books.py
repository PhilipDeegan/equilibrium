import argparse

import numpy as np
from ehlat import curlT
from helix import helix_A, launch
from remain import RField


def Q(p, C):
    g = curlT(C)
    return sum(
        float(
            (p[d].astype(float) ** 2).sum()
            + (C[d].astype(float) ** 2).sum()
            - 0.5 * (p[d] * g[d]).astype(float).sum()
        )
        for d in range(3)
    )


def helicity(p, lam):
    py = p[1].mean(axis=(1, 2)).astype(float)
    pz = p[2].mean(axis=(1, 2)).astype(float)
    e = (py**2 + pz**2).sum()
    return (py * np.gradient(pz) - pz * np.gradient(py)).sum() / e * lam / (
        2 * np.pi
    ), e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Ks", default="30,100,300,1000,10000")
    ap.add_argument("--n", type=int, default=3200)
    ap.add_argument("--Lx", type=int, default=2048)
    a = ap.parse_args()
    sh = (a.Lx, 2, 2)
    lam, sig = 32.0, 48.0
    print(
        "books: invariant of the exact rule W = |p|^2 + |C|^2 - p.curlT(C)/2 (conserved to 4e-10 unrounded). Integer runs: W of "
        "the integer fields vs W of the full fields (integer + kept remainder/2: p~ = p + Rp/2, C~ = C + Rc/2, which obey the exact "
        "rule driven by the remainder through the same curls -- the remainder as a weakly coupled field, coupling ~ 1/K). "
        "Relative drift of W; turns (helicity/energy) of integer vs full push",
        flush=True,
    )
    for K in [float(v) for v in a.Ks.split(",")]:
        A = helix_A(sh, lam, sig, 400, K * lam / (2 * np.pi), 1)
        runs = {}
        for mode in ("away", "carry"):
            F = RField(sh, 10**9, mode)
            launch(F, A, -1.0)
            runs[mode] = F
        full = lambda F: (
            [F.push()[d] + F.Rp[d] / 2 for d in range(3)],
            [F.C[d] + F.Rc[d] / 2 for d in range(3)],
        )
        W0 = {m: Q(F.push(), F.C) for m, F in runs.items()}
        Wf0 = Q(*full(runs["carry"]))
        out = []
        for k in range(1, a.n + 1):
            for F in runs.values():
                F.step()
            if k in (200, 800, 3200):
                wa = Q(runs["away"].push(), runs["away"].C) / W0["away"] - 1
                wc = Q(runs["carry"].push(), runs["carry"].C) / W0["carry"] - 1
                pf, Cf = full(runs["carry"])
                wf = Q(pf, Cf) / Wf0 - 1
                hi, _ = helicity(runs["carry"].push(), lam)
                hf, _ = helicity(pf, lam)
                rres = sum(
                    float(
                        (runs["carry"].Rp[d] ** 2).sum() / 4
                        + (runs["carry"].Rc[d] ** 2).sum() / 4
                    )
                    for d in range(3)
                )
                out.append(
                    f"step {k}: W drift away {wa:+.2e}, carry {wc:+.2e}, full {wf:+.2e}; remainder share {rres / Wf0:.1e}; "
                    f"turns int {hi:+.3f} full {hf:+.3f}"
                )
        print(f"  K {K:g}: " + " | ".join(out), flush=True)


if __name__ == "__main__":
    main()
