import argparse
import time

import numpy as np

from gate import Gate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--T", type=int, default=4)
    ap.add_argument("--Toff", type=int, default=2)
    ap.add_argument("--sep", type=int, default=8)
    ap.add_argument("--R", type=float, default=6)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--steps", type=int, default=150000)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    g = Gate(a.n, a.T, Toff=a.Toff)
    c = a.n // 2
    src = [(c - a.sep // 2, c, c), (c + a.sep - a.sep // 2, c, c)]
    P = g.pos()
    near = []
    for k in (0, 1):
        dA = np.linalg.norm(P[k] - np.array(src[0]), axis=-1)
        dB = np.linalg.norm(P[k] - np.array(src[1]), axis=-1)
        g.ground[k] = (dA > a.R) & (dB > a.R)
        near.append((dA < dB, dB < dA))
    t0 = time.time()
    rec = []
    for s in range(a.steps):
        if s % a.every == 0:
            for x in src:
                g.s[0][x] += 1
        sent, ab = g.step()
        if s % 10 == 0:
            sA = sum(int((g.s[k][near[k][0]] - 1).sum()) for k in (0, 1))
            sB = sum(int((g.s[k][near[k][1]] - 1).sum()) for k in (0, 1))
            rec.append((s, sA, sB, ab))
        if s % (a.steps // 10) == 0:
            print(
                f"  step {s}: stored A {rec[-1][1]}, B {rec[-1][2]} | {time.time() - t0:.0f}s",
                flush=True,
            )
    r = np.array(rec)
    late = r[len(r) // 2 :]
    A, B = late[:, 1].astype(float), late[:, 2].astype(float)
    dA, dB = np.diff(A), np.diff(B)
    print(
        f"exchange: n {a.n}, T {a.T} off {a.Toff}, sources {a.sep} apart, each +1 every {a.every}, ground beyond {a.R} of both"
    )
    print(
        f"  late storage A mean {A.mean():.0f} std {A.std():.0f}, B mean {B.mean():.0f} std {B.std():.0f}; corr(A, B) {np.corrcoef(A, B)[0, 1]:+.3f}, "
        f"corr of changes {np.corrcoef(dA, dB)[0, 1]:+.3f}"
    )
    for lag in (1, 5, 20, 50, 100):
        print(
            f"  corr(dA(t), dB(t + {lag * 10})) {np.corrcoef(dA[:-lag], dB[lag:])[0, 1]:+.3f}, corr(dB(t), dA(t + {lag * 10})) {np.corrcoef(dB[:-lag], dA[lag:])[0, 1]:+.3f}"
        )
    big = lambda d: np.where(d < -np.percentile(-d, 99))[0]
    bA, bB = big(dA), big(dB)
    print(
        f"  big drops (top 1 %): A {len(bA)}, B {len(bB)}; B drop within 50 steps of an A drop: {np.mean([np.any(np.abs(bB - i) <= 5) for i in bA]):.2f}"
    )
    if a.out:
        np.save(a.out, r)


if __name__ == "__main__":
    main()
