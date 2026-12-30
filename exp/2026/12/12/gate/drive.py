import argparse
import time

import numpy as np

from gate import Gate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--T", type=int, default=2)
    ap.add_argument("--J", type=int, default=1)
    ap.add_argument("--Toff", type=int, default=None)
    ap.add_argument("--R", type=float, default=12)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    g = Gate(a.n, a.T, J=a.J, Toff=a.Toff)
    c = a.n // 2
    P = g.pos()
    for k in (0, 1):
        g.ground[k] = np.linalg.norm(P[k] - c, axis=-1) > a.R
    t0 = time.time()
    out, stored, moving = [], [], []
    added = 0
    for s in range(a.steps):
        if s % a.every == 0:
            g.s[0][c, c, c] += 1
            added += 1
        sent, ab = g.step()
        out.append(ab)
        moving.append(sent)
        stored.append(g.total() - g.floor * 2 * a.n**3)
    out, stored, moving = np.array(out), np.array(stored), np.array(moving)
    print(
        f"drive: n {a.n}, T {a.T} (off {g.Toff}), J {a.J}, ground r > {a.R} (absorbs back to floor), +1 at centre every {a.every} | {time.time() - t0:.0f}s"
    )
    first = int(np.argmax(out > 0))
    print(
        f"  first output at step {first}; stored then {stored[first]}; added {added}, absorbed {out.sum()}, stored at end {stored[-1]}"
    )
    w = 1000
    for lo in range(0, a.steps, a.steps // 10):
        seg = out[lo : lo + w]
        print(
            f"  steps {lo:6d}-{lo + w}: stored {stored[lo + w - 1]:6d}, output mean {seg.mean():.3f} (input {1 / a.every:.3f}), "
            f"max/step {seg.max()}, zero-output steps {np.mean(seg == 0):.2f}, sites moving mean {moving[lo:lo + w].mean():.1f}"
        )
    late = out[a.steps // 2 :]
    k = np.arange(1, 400)
    x = late - late.mean()
    ac = np.array([np.dot(x[:-j], x[j:]) for j in k]) / np.dot(x, x)
    pk = k[1:][np.argmax(ac[1:])]
    print(
        f"  late output: mean {late.mean():.4f}, std {late.std():.4f}, autocorrelation peak at lag {pk} ({ac[pk - 1]:.3f})"
    )
    bursts, cur = [], 0
    for v in late:
        if v > 0:
            cur += v
        elif cur:
            bursts.append(cur)
            cur = 0
    b = np.array(bursts)
    if b.size:
        print(
            f"  late output bursts (runs of nonzero steps): {b.size}, size mean {b.mean():.1f}, max {b.max()}, "
            f"quantiles 50/90/99 {np.percentile(b, 50):.0f}/{np.percentile(b, 90):.0f}/{np.percentile(b, 99):.0f}"
        )
    if a.out:
        np.savez(a.out, out=out, stored=stored, moving=moving)


if __name__ == "__main__":
    main()
