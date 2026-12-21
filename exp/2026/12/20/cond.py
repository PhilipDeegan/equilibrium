import argparse

import numpy as np
from pairq3 import Field, band, launch


def run(d, sigma, cap, sh, n, K, seed):
    F = Field(sh, 100000)
    if d:
        F.carriers(np.random.default_rng(seed).random(sh) < 1 / d**3, sigma, cap)
    x0 = sh[0] // 2
    launch(F, band(sh, 0, K, 6, x0))
    amps = []
    for k in range(1, n + 1):
        F.step()
        if k % 100 == 0:
            cy = F.C[1].mean(axis=(1, 2)).astype(float)
            pz = F.push()[2].mean(axis=(1, 2)).astype(float)
            r = slice(x0 + k // 2 - 40, x0 + k // 2 + 40)
            amps.append(np.sqrt((cy[r] ** 2).sum() + (pz[r] ** 2).sum()))
    f = 0 if not d else float(F.car.mean())
    held = 0 if not d else int(sum(np.abs(s).sum() for s in F.store))
    return amps, f, held


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", default="8,4")
    ap.add_argument("--sigmas", default="0.03,0.1,0.3,1")
    ap.add_argument("--cap", type=int, default=-1)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--K", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    sh = (1536, 8, 8)
    cap = None if a.cap < 0 else a.cap
    base, _, _ = run(0, 0, None, sh, a.n, a.K, a.seed)
    print(
        f"cond: coherent pulse amplitude (rms of the plane-averaged pattern over the pulse window) after crossing carriers; carriers at random sites move "
        f"push into their store by sigma per step (conduction), store cap {cap if cap is not None else 'unlimited'} (full = rejects further intake, gives back when the field reverses); no-carrier amplitude {base[0]:.1f} -> {base[-1]:.1f}; prediction for the coherent part (uniform "
        f"conduction f*sigma): amplitude x exp(-f*sigma*steps/2)",
        flush=True,
    )
    for d in [int(x) for x in a.ds.split(",")]:
        for s in [float(x) for x in a.sigmas.split(",")]:
            amps, f, held = run(d, s, cap, sh, a.n, a.K, a.seed)
            rel = [amps[i] / base[i] for i in range(len(amps))]
            pred = [np.exp(-f * s * 100 * (i + 1) / 2) for i in range(len(amps))]
            print(
                f"  d {d} (f {f:.4f}) sigma {s}: amplitude / no-carrier at steps 100..{a.n}: "
                + " ".join(f"{r:.3f}" for r in rel)
                + "  | uniform-conduction prediction: "
                + " ".join(f"{p:.3f}" for p in pred)
                + f" | held |push| {held}",
                flush=True,
            )


if __name__ == "__main__":
    main()
