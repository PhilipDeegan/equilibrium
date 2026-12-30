import numpy as np

from fredkin import counts

DIRS = {"[100]": (1, 0, 0), "[110]": (1, 1, 0), "[111]": (1, 1, 1)}


def run(mask, n, T, seed_prev):
    lut = ((mask >> np.arange(15)) & 1).astype(np.uint8)
    A = np.zeros((n, n, n), np.uint8)
    B = np.zeros_like(A)
    c = n // 2
    A[c, c, c] = 1
    PA, PB = (A.copy(), B.copy()) if seed_prev else (np.zeros_like(A), np.zeros_like(B))
    CA, CB = A, B
    ia = np.indices(A.shape).reshape(3, -1).T * 2 - 2 * c
    ib = ia + 1
    pos = np.concatenate([ia, ib]).astype(float)
    rows = []
    for t in range(1, T + 1):
        na, nb = counts(CA, CB, (0, 1, 2))
        NA, NB = lut[na] ^ PA, lut[nb] ^ PB
        PA, PB, CA, CB = CA, CB, NA, NB
        on = np.concatenate([CA.ravel(), CB.ravel()]).astype(bool)
        p = pos[on]
        r = np.linalg.norm(p, axis=1) / 2
        ext = (
            {
                k: (p @ (np.array(d) / np.linalg.norm(d))).max() / 2
                for k, d in DIRS.items()
            }
            if len(p)
            else {}
        )
        rows.append(
            (
                t,
                int(on.sum()),
                r.max() if len(p) else 0,
                np.median(r) if len(p) else 0,
                ext,
            )
        )
    return rows


RULES = {
    "parity (f = count odd)": sum(1 << k for k in range(1, 15, 2)),
    "f=1 only at count 1": 1 << 1,
    "f=1 at counts 1,2": (1 << 1) | (1 << 2),
    "f=1 at counts 1..14": sum(1 << k for k in range(1, 15)),
}

if __name__ == "__main__":
    for name, mask in RULES.items():
        for seed_prev in (False, True):
            rows = run(mask, 40, 14, seed_prev)
            print(
                f"{name}, seed one cell, previous {'= current' if seed_prev else 'empty'}:",
                flush=True,
            )
            for t, pop, rmax, rmed, ext in rows:
                if t in (1, 2, 4, 6, 8, 10, 12, 14):
                    e = " ".join(f"{k}:{v:.2f}" for k, v in ext.items())
                    print(
                        f"   t={t:2d} on={pop:6d} r_max={rmax:5.2f} r_median={rmed:5.2f} front {e}",
                        flush=True,
                    )
