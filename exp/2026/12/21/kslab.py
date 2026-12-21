import numpy as np
from kelvinpair import LINKS
from kelvintok import launch, shift
from kpairs import KP, W
from siteceil import POLS

nx, x0 = 1024, 500.0
X = [2 * np.arange(nx) + s for s in range(2)]
prof = (
    lambda xx: 100.0
    * np.exp(-((xx - x0) ** 2) / (2 * 64.0**2))
    * np.cos(2 * np.pi * (xx - x0) / 32)
)


def run(pol, nsite, pw, mode, steps=1200):
    P = KP((nx, 1, 1), 10**12, 10**5, 0.0, S=1, exact=True, pw=pw)
    launch(P, prof, pol, 1.0)
    ns = [nsite(X[s].astype(float))[:, None, None] for s in range(2)]
    for s in range(2):
        if mode == "mean":
            P.nn[s] = np.stack([(ns[s] + shift(ns, s, LINKS[i])) / 2 for i in range(7)])
        else:
            P.nn[s] = np.stack([ns[s] for _ in range(7)])
    P.nn = [v.astype(float) for v in P.nn]
    h0 = P.H()
    for _ in range(steps):
        P.step()
    d = [(W * P.p[s] ** 2).sum(axis=(0, 2, 3)) for s in range(2)]
    tr = sum(d[s][X[s] > 1100].sum() for s in range(2))
    tot = sum(d[s].sum() for s in range(2))
    return tr / tot, P.H() / h0 - 1


cases = {
    "uniform": lambda x: np.full_like(x, 300.0),
    "slab": lambda x: 300.0 * ((x > 800) & (x < 900)),
    "smooth slab": lambda x: 300.0 * np.exp(-(((x - 850) / 30.0) ** 2)),
}
print(
    "kslab: float Kelvin pair with a FIXED pair profile (no creation), Qd 1e5; share of push energy beyond x 1100 after "
    "1200 steps (transmitted part of the right-moving half), pol y vs yz; link n = mean of end sites or own site; pw = "
    "plasma weighted by link weight",
    flush=True,
)
for name, f in cases.items():
    for pw in (False, True):
        for mode in ("mean", "own"):
            r = {pn: run(pol, f, pw, mode) for pn, pol in POLS.items()}
            print(
                f"  {name} pw {pw} n {mode}: y {r['y'][0]:.4f} yz {r['yz'][0]:.4f} ratio {r['y'][0] / max(r['yz'][0], 1e-12):.3f} "
                f"(H drift {r['y'][1]:.0e} {r['yz'][1]:.0e})",
                flush=True,
            )
