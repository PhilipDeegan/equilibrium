import numpy as np

HEX = np.array([(a, b, c) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], float)
SQ = np.array(
    [(2, 0, 0), (-2, 0, 0), (0, 2, 0), (0, -2, 0), (0, 0, 2), (0, 0, -2)], float
)
DIRS = {
    "[100]": (1, 0, 0),
    "[110]": (1, 1, 0),
    "[111]": (1, 1, 1),
    "[210]": (2, 1, 0),
    "[321]": (3, 2, 1),
}


def S(k, wh, ws):
    return wh * (2 - 2 * np.cos(HEX @ k)).sum() + ws * (2 - 2 * np.cos(SQ @ k)).sum()


def phase_speed(k, wh, ws, courant):
    s = S(k, wh, ws)
    dt = courant
    w = 2 / dt * np.arcsin(min(1.0, dt / 2 * np.sqrt(s)))
    return w / np.linalg.norm(k)


WEIGHTS = {
    "equal (1/7 each, 14 neighbours)": (1 / 7, 1 / 7),
    "isotropic (hex 1/6, square 1/12)": (1 / 6, 1 / 12),
}
for name, (wh, ws) in WEIGHTS.items():
    second = 8 * wh + 8 * ws
    wh, ws = wh / second, ws / second
    print(
        f"{name}: second moment normalised; phase speed / c by direction, cells per wavelength N (cell = square hop)",
        flush=True,
    )
    for courant in (1e-3, 0.5):
        print(
            f"  time step {'-> 0' if courant < 0.01 else courant} (in cell / c):",
            flush=True,
        )
        for N in (2, 3, 4, 6, 8, 16, 32, 64):
            lam = 2.0 * N
            v = {}
            for k_, d in DIRS.items():
                u = np.array(d, float) / np.linalg.norm(d)
                v[k_] = phase_speed(2 * np.pi / lam * u, wh, ws, courant)
            vals = np.array(list(v.values()))
            print(
                f"    N={N:3d} "
                + " ".join(f"{k_}:{x:.4f}" for k_, x in v.items())
                + f"  anisotropy {(vals.max() - vals.min()) / vals.mean():.1e} mean error {abs(vals.mean() - 1):.1e}",
                flush=True,
            )
