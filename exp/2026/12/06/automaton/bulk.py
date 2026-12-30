import numpy as np

from fredkin import counts
from shells import RULES

DIRS = {
    "[100]": (1, 0, 0),
    "[110]": (1, 1, 0),
    "[111]": (1, 1, 1),
    "[210]": (2, 1, 0),
    "[321]": (3, 2, 1),
}
COS = np.cos(np.radians(12))


def sym(d):
    out = set()
    import itertools

    for p in itertools.permutations(d):
        for s in itertools.product((1, -1), repeat=3):
            out.add(tuple(a * b for a, b in zip(p, s)))
    return [np.array(v, float) / np.linalg.norm(v) for v in out]


def run(mask, n, T, checkpoints):
    lut = ((mask >> np.arange(15)) & 1).astype(np.uint8)
    c = n // 2
    CA = np.zeros((n, n, n), np.uint8)
    CB = np.zeros_like(CA)
    CA[c, c, c] = 1
    PA, PB = np.zeros_like(CA), np.zeros_like(CB)
    ia = np.indices(CA.shape).reshape(3, -1).T * 2 - 2 * c
    pos = np.concatenate([ia, ia + 1]).astype(float) / 2
    r = np.linalg.norm(pos, axis=1)
    u = pos / np.maximum(r, 1e-9)[:, None]
    cones = {
        k: np.max(np.stack([u @ v for v in sym(d)]), axis=0) > COS
        for k, d in DIRS.items()
    }
    sw = np.zeros(len(pos))
    out = {}
    for t in range(1, T + 1):
        na, nb = counts(CA, CB, (0, 1, 2))
        NA, NB = lut[na] ^ PA, lut[nb] ^ PB
        sw += np.concatenate([(NA != CA).ravel(), (NB != CB).ravel()])
        PA, PB, CA, CB = CA, CB, NA, NB
        if t in checkpoints:
            res = {}
            for k, m in cones.items():
                w = sw[m]
                res[k] = (w @ r[m]) / w.sum() / t if w.sum() else 0.0
            out[t] = res
    return out


if __name__ == "__main__":
    cps = (8, 16, 24, 30)
    for name, mask in RULES.items():
        out = run(mask, 64, max(cps), cps)
        print(
            f"{name}: switch-weighted mean radius / t by direction (12 deg cones)",
            flush=True,
        )
        for t, res in out.items():
            v = list(res.values())
            print(
                f"   t={t:2d} "
                + " ".join(f"{k}:{x:.3f}" for k, x in res.items())
                + f"  spread {max(v) - min(v):.3f} relative {(max(v) - min(v)) / np.mean(v):.3f}",
                flush=True,
            )
