import sys

import numpy as np

from swap import Swap, start


def run(st, f, n, settle=3000, window=600):
    E = int(round(f * 2 * n**3))
    w = Swap(n, "context")
    start(w, st, E, np.random.default_rng(3))
    first_rep = None
    seen = {}
    pairs = []
    for s in range(settle + window):
        if s >= settle - window:
            key = w.s[0].tobytes() + w.s[1].tobytes()
            if key in seen and first_rep is None:
                first_rep = (seen[key], s - seen[key])
            seen.setdefault(key, s)
        p = w.step()
        if s >= settle:
            pairs.append(p)
    x = np.concatenate([(w.s[k] - 1).ravel() for k in (0, 1)])
    lv = np.bincount(x)
    per = f"period {first_rep[1]}" if first_rep else "no repeat"
    print(
        f"{st:6s} n {n:2d} fill {f:.2f} (E {E}): {per}, swapping pairs {np.mean(pairs):.0f} = {np.mean(pairs) / max(E, 1):.3f} per count, "
        f"levels {dict(enumerate(lv.tolist()))}, ev-od {(w.s[0] - w.s[1]).mean():+.3f}",
        flush=True,
    )


if __name__ == "__main__":
    run(sys.argv[1], float(sys.argv[2]), int(sys.argv[3]))
