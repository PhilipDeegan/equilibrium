import argparse
import copy
import time

import numpy as np

from scale import density, make

FAM = {
    "[100]": [v for a in range(3) for s in (1, -1) for v in [np.eye(3)[a] * s]],
    "[110]": [
        np.array(v, float) / np.sqrt(2)
        for v in [(a, b, 0) for a in (1, -1) for b in (1, -1)]
        + [(a, 0, b) for a in (1, -1) for b in (1, -1)]
        + [(0, a, b) for a in (1, -1) for b in (1, -1)]
    ],
    "[111]": [
        np.array((a, b, c), float) / np.sqrt(3)
        for a in (1, -1)
        for b in (1, -1)
        for c in (1, -1)
    ],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=162)
    ap.add_argument("--w", type=int, default=27)
    ap.add_argument("--amp", type=int, default=2)
    ap.add_argument("--settle", type=int, default=300)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    n, c = a.n, a.n // 2
    t0 = time.time()
    g = make(n, 4, a.settle, a.seed)
    P = [
        np.indices((n,) * 3).transpose(1, 2, 3, 0).astype(float) + h for h in (0.0, 0.5)
    ]
    X = [((p - c) + n / 2) % n - n / 2 for p in P]
    rr = [np.linalg.norm(x, axis=-1) for x in X]
    h = copy.deepcopy(g)
    for k in (0, 1):
        h.r[k][rr[k] <= a.w / 2] += a.amp
    print(
        f"aniso: n {n}, bump +{a.amp} within radius {a.w / 2}, seed {a.seed}, settled {a.settle} ({time.time() - t0:.0f}s)",
        flush=True,
    )
    rec = {}
    for s in range(1, a.steps + 1):
        g.step()
        h.step()
        if s % 8 == 0:
            d = [density(h)[k] - density(g)[k] for k in (0, 1)]
            row = {}
            for L in (1, 3, 9):
                b = n // L
                f = sum(
                    dk[: b * L, : b * L, : b * L]
                    .reshape(b, L, b, L, b, L)
                    .sum(axis=(1, 3, 5))
                    for dk in d
                ).astype(float)
                ctr = (np.indices((b,) * 3).transpose(1, 2, 3, 0) + 0.5) * L - 0.5
                xb = ((ctr - c) + n / 2) % n - n / 2
                rb = np.linalg.norm(xb, axis=-1)
                u = xb / np.maximum(rb, 1e-9)[..., None]
                for name, vs in FAM.items():
                    cos = np.max(np.stack([u @ v for v in vs]), axis=0)
                    m = (cos > 0.97) & (rb > a.w / 2)
                    row[(L, name)] = (
                        float((f[m] * rb[m]).sum()),
                        float(f[m].sum()),
                        float((f[m] * rb[m] ** 2).sum()),
                    )
            rec[s] = row
            print(
                f"  t {s}: "
                + " ".join(
                    f"L{L}{nm}:{row[(L, nm)][0] / row[(L, nm)][1] if row[(L, nm)][1] else 0:.1f}"
                    for L in (1, 3, 9)
                    for nm in FAM
                )
                + f" | {time.time() - t0:.0f}s",
                flush=True,
            )
    if a.out:
        np.save(a.out, rec, allow_pickle=True)


if __name__ == "__main__":
    main()
