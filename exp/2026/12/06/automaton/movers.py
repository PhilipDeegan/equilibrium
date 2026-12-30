import itertools

import numpy as np

from pair_moves import jumps

COLS = [np.array(c) for c in ((1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1))]


def catalog(J, pmax):
    J = [np.array(v) / 2 for v in J]
    rows = []
    for P in range(1, pmax + 1):
        speeds = {}
        for seq in itertools.product(range(len(J)), repeat=P):
            v = sum(J[i] for i in seq) / P
            s = round(float(np.linalg.norm(v)), 4)
            speeds[s] = speeds.get(s, 0) + 1
        moving = {s: c for s, c in speeds.items() if s > 0}
        rows.append((P, len(J) ** P, len(moving), min(moving), max(moving), 2 * P))
    return rows


for name, J in (
    ("columnar (1,1,1)", jumps("hex", COLS[0])),
    (
        "mixed (all 4 orientations, 26 jumps)",
        sorted(set().union(*[set(jumps("hex", c)) for c in COLS])),
    ),
):
    print(f"background {name}: {len(J)} jumps per event", flush=True)
    for P, nseq, nspeed, smin, smax, K in catalog(J, 3):
        print(
            f"  period {P}: {nseq} jump sequences, {nspeed} distinct nonzero speeds, "
            f"{smin:.3f}-{smax:.3f} cells/event; switches per cycle K = {K}, energy per event 2 -> E/nu = K = {K}",
            flush=True,
        )
