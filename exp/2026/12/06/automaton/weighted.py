import argparse
import itertools
import time

import numpy as np

from bulk import COS, DIRS, sym
from fredkin import HEX_A, HEX_B, SQ_SHIFTS


def hs_counts(A, B):
    ha = np.zeros(A.shape, np.uint8)
    hb = np.zeros(B.shape, np.uint8)
    sa = np.zeros(A.shape, np.uint8)
    sb = np.zeros(B.shape, np.uint8)
    for s in SQ_SHIFTS:
        sa += np.roll(A, s, axis=(0, 1, 2))
        sb += np.roll(B, s, axis=(0, 1, 2))
    for s in HEX_A:
        ha += np.roll(B, s, axis=(0, 1, 2))
    for s in HEX_B:
        hb += np.roll(A, s, axis=(0, 1, 2))
    return ha, sa, hb, sb


class Geo:
    def __init__(self, n):
        c = n // 2
        ia = np.indices((n, n, n)).reshape(3, -1).T * 2 - 2 * c
        pos = np.concatenate([ia, ia + 1]).astype(float) / 2
        self.r = np.linalg.norm(pos, axis=1)
        u = pos / np.maximum(self.r, 1e-9)[:, None]
        self.cones = {
            k: np.max(np.stack([u @ v for v in sym(d)]), axis=0) > COS
            for k, d in DIRS.items()
        }
        self.n, self.c = n, c


def run(table, geo, T, checkpoints):
    n, c = geo.n, geo.c
    CA = np.zeros((n, n, n), np.uint8)
    CB = np.zeros_like(CA)
    CA[c, c, c] = 1
    PA, PB = np.zeros_like(CA), np.zeros_like(CB)
    sw = np.zeros(2 * n**3)
    out = {}
    for t in range(1, T + 1):
        ha, sa, hb, sb = hs_counts(CA, CB)
        NA, NB = table[ha, sa] ^ PA, table[hb, sb] ^ PB
        sw += np.concatenate([(NA != CA).ravel(), (NB != CB).ravel()])
        PA, PB, CA, CB = CA, CB, NA, NB
        if t in checkpoints:
            v = []
            for m in geo.cones.values():
                w = sw[m]
                v.append((w @ geo.r[m]) / w.sum() / t if w.sum() else 0.0)
            out[t] = (np.array(v), int(CA.sum() + CB.sum()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    geo = Geo(40)
    t0 = time.time()
    scored = []
    for k in range(args.samples):
        table = rng.integers(0, 2, size=(9, 7)).astype(np.uint8)
        table[0, 0] = 0
        out = run(table, geo, 16, (16,))
        v, pop = out[16]
        if v.min() <= 0:
            continue
        scored.append(((v.max() - v.min()) / v.mean(), k, table))
        if (k + 1) % 250 == 0:
            best = min(s[0] for s in scored)
            print(
                f"  {k + 1} sampled, best relative spread at t 16 {best:.3f}, {time.time() - t0:.0f}s",
                flush=True,
            )
    scored.sort(key=lambda s: s[0])
    print(
        f"hex/square tables f(h, s), f(0,0)=0, random {args.samples}: spread at t 16 quantiles "
        f"min {scored[0][0]:.3f} 10% {scored[len(scored) // 10][0]:.3f} median {scored[len(scored) // 2][0]:.3f}",
        flush=True,
    )
    geo2 = Geo(72)
    for spread, k, table in scored[:8]:
        out = run(table, geo2, 34, (8, 16, 24, 34))
        row = " ".join(
            f"t{t}:{(v.max() - v.min()) / v.mean():.3f}" for t, (v, p) in out.items()
        )
        on = [(h, s) for h, s in itertools.product(range(9), range(7)) if table[h, s]]
        print(
            f"  sample {k}: spread {row}; fires at (hex,square) {on[:12]}{' ...' if len(on) > 12 else ''}",
            flush=True,
        )


if __name__ == "__main__":
    main()
