import argparse

import numpy as np

from creutz3 import HEX_E, HEX_O, Release
from q2r import roll


class Refract(Release):
    def __init__(self, s, d, rest):
        super().__init__(s, d, 8)
        self.rest = rest
        self.z = [np.zeros(d[0].shape, np.int64), np.zeros(d[0].shape, np.int64)]
        self.fired = [np.zeros(d[0].shape, bool), np.zeros(d[0].shape, bool)]

    def topple(self, k):
        other = 1 - k
        offs = HEX_O if other == 1 else HEX_E
        self.z[k] = np.maximum(self.z[k] - 1, 0)
        top = (self.d[k] >= 8) & (self.z[k] == 0)
        self.z[k] = np.where(top, self.rest + 1, self.z[k])
        self.fired[k] = top
        t = top.astype(np.int64)
        self.d[k] = self.d[k] - 8 * t
        self.d[other] = self.d[other] + sum(roll(t, o) for o in offs)
        return int(t.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--fill", type=float, default=6.0)
    ap.add_argument("--rest", type=int, default=0)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    n, c = a.n, a.n // 2
    rng = np.random.default_rng(a.seed)
    lo = int(np.floor(a.fill))
    d = [np.minimum(lo + (rng.random((n,) * 3) < a.fill - lo), 7) for _ in (0, 1)]
    s = [np.ones((n,) * 3), np.ones((n,) * 3)]
    g = Refract(s, d, a.rest)
    P = [
        np.indices((n,) * 3).transpose(1, 2, 3, 0).astype(float) + h for h in (0.0, 0.5)
    ]
    X = [((p - c) + n / 2) % n - n / 2 for p in P]
    rr = [np.linalg.norm(x, axis=-1) for x in X]
    U = [x / np.maximum(r, 1e-9)[..., None] for x, r in zip(X, rr)]
    fam = {
        "100": [(1, 0, 0), (0, 1, 0), (0, 0, 1)],
        "110": [(1, 1, 0), (1, 0, 1), (0, 1, 1)],
        "111": [(1, 1, 1)],
    }
    cone = {
        nm: [
            np.max(
                np.stack([np.abs(u @ (np.array(v) / np.linalg.norm(v))) for v in vs]), 0
            )
            > 0.95
            for u in U
        ]
        for nm, vs in fam.items()
    }
    g.d[0][rr[0] <= 1.5] += 8
    T0 = g.total()
    print(
        f"refractory build-and-release: ordered walls, stores random mean {a.fill} (cap 7), rest {a.rest} own turns after a release, n {n}, bump +8 within r 1.5"
    )
    for t in range(1, a.steps + 1):
        g.step()
        if t % 8 == 0:
            f = [g.fired[k] for k in (0, 1)]
            nf = sum(int(x.sum()) for x in f)
            if nf == 0:
                print(
                    f"  t {t:3d}: no releases; walls {g.bonds()}, conserved {g.total() == T0}"
                )
                break
            rf = np.concatenate([rr[k][f[k]] for k in (0, 1)])
            dirs = " ".join(
                f"[{nm}] {np.concatenate([rr[k][f[k] & cone[nm][k]] for k in (0, 1)]).mean() if any((f[k] & cone[nm][k]).any() for k in (0, 1)) else 0:5.1f}"
                for nm in fam
            )
            print(
                f"  t {t:3d}: releasing {nf:7d}, r mean {rf.mean():5.1f} p10 {np.percentile(rf, 10):5.1f} p90 {np.percentile(rf, 90):5.1f}, mean r by direction {dirs}, walls {g.bonds()}, conserved {g.total() == T0}",
                flush=True,
            )


if __name__ == "__main__":
    main()
