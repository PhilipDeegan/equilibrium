import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "magnet"))
from domains import bcc


def setup(n, rin_frac):
    nbr = bcc(n)
    idx = np.arange(2 * n**3)
    c = idx % n**3
    pos = (
        np.stack([c // (n * n), (c // n) % n, c % n], 1).astype(float)
        + 0.5 * (idx // n**3)[:, None]
    )
    r = np.linalg.norm(pos - n / 2, axis=1)
    rout = n / 2 - 1.5
    rin = rin_frac * rout
    inside = r < rout
    core = r < rin
    outer = (r >= rout - 1.0) & inside
    free = inside & ~core & ~outer
    return nbr, pos, r, rin, rout, inside, core, outer, free


CMIN = None
KAP = 0.1


def energy(q, nbr, mask):
    dots = np.einsum("ik,imk->im", q, q[nbr])
    e = 4 * (1 - dots**2)
    if CMIN is not None:
        d2 = np.maximum(dots**2, CMIN + 1e-9)
        e = e + KAP * (1 / (d2 - CMIN) - 1 / (1 - CMIN))
    m = mask[:, None] & mask[nbr]
    return 0.5 * (e * m).sum()


def relax(q, nbr, free, mask, steps, eta, report):
    hist = []
    for s in range(steps):
        qn = q[nbr]
        dots = np.einsum("ik,imk->im", q, qn) * mask[nbr]
        w = 8 * dots
        if CMIN is not None:
            w = w + KAP * 2 * dots / np.maximum(dots**2 - CMIN, 1e-6) ** 2
        g = np.einsum("im,imk->ik", w, qn)
        g -= np.einsum("ik,ik->i", g, q)[:, None] * q
        step = eta * g[free]
        sn = np.linalg.norm(step, axis=1)
        step *= np.minimum(1.0, 0.02 / np.maximum(sn, 1e-12))[:, None]
        q[free] += step
        q[free] /= np.linalg.norm(q[free], axis=1)[:, None]
        if (s + 1) % report == 0:
            hist.append(energy(q, nbr, mask))
    return q, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--rin", type=float, default=0.3)
    ap.add_argument("--turns", default="0,1,2,3")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--eta", type=float, default=0.02)
    ap.add_argument("--noise", type=float, default=0.05)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--maxturn", type=float, default=0.0)
    a = ap.parse_args()
    global CMIN
    if a.maxturn > 0:
        CMIN = np.cos(np.radians(a.maxturn) / 2) ** 2
    t0 = time.time()
    nbr, pos, r, rin, rout, inside, core, outer, free = setup(a.n, a.rin)
    print(
        f"belt: BCC {a.n}^3 x2, ball r < {rout:.1f} ({inside.sum()} sites, 8 nbrs); each site a 3D orientation (unit quaternion, q and -q "
        f"the same orientation); neighbour cost 4(1-(q_i.q_j)^2) = 3 - tr(R_i^T R_j); outer shell held at rest (surroundings), core "
        f"r < {rin:.1f} turned about z by N x 360 deg, start = smooth radial twist + noise {a.noise}, {a.seeds} seeds; relax by local "
        f"steps (no jumps); bond turn limit {a.maxturn or 'none'} deg (finite stretch) | {time.time() - t0:.0f}s",
        flush=True,
    )
    for N in [int(v) for v in a.turns.split(",")]:
        res = []
        for seed in range(a.seeds):
            rng = np.random.default_rng(seed)
            f = np.clip((rout - 1.0 - r) / (rout - 1.0 - rin), 0, 1)
            ang = 2 * np.pi * N * f
            q = np.stack([np.cos(ang / 2), 0 * ang, 0 * ang, np.sin(ang / 2)], 1)
            q[free] += a.noise * rng.normal(size=(free.sum(), 4))
            q /= np.linalg.norm(q, axis=1)[:, None]
            e0 = energy(q, nbr, inside)
            q, hist = relax(q, nbr, free, inside, a.steps, a.eta, a.steps // 6)
            tilt = np.degrees(
                np.arccos(
                    np.clip(
                        np.abs(q[free, 3])
                        / np.maximum(np.linalg.norm(q[free, 1:], axis=1), 1e-12),
                        0,
                        1,
                    )
                )
            ).max()
            dmin = np.degrees(
                2
                * np.arccos(
                    np.clip(
                        np.abs(np.einsum("ik,imk->im", q, q[nbr]))[
                            inside[:, None] & inside[nbr]
                        ],
                        0,
                        1,
                    )
                )
            ).max()
            res.append((e0, hist, tilt, dmin))
        print(
            f"  core turned {N} x 360 deg: start energy {np.mean([x[0] for x in res]):9.2f} -> relaxation "
            + " ".join(f"{np.mean([x[1][k] for x in res]):8.3f}" for k in range(6))
            + f" | seeds final {' '.join(f'{x[1][-1]:.3f}' for x in res)} | max axis tilt {max(x[2] for x in res):.0f} deg | largest bond turn {max(x[3] for x in res):.0f} deg | {time.time() - t0:.0f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
