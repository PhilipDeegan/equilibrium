import numpy as np
from kelvinpair import LINKS
from sitepairs import POLS, KPs, W, klaunch

x0 = 700.0
prof = (
    lambda xx: 1.3e5
    * np.exp(-((xx - x0) ** 2) / (2 * 64.0**2))
    * np.cos(2 * np.pi * (xx - x0) / 32)
)
lv = LINKS.astype(float)


def split(v):
    out = [0.0, 0.0]
    for s in range(2):
        q = v[s].astype(float)
        E = np.tensordot(WSTAR_l := (W[:, 0, 0, 0][:, None] * lv), q, axes=(0, 0)) / 16
        fit = np.tensordot(lv, E, axes=(1, 0))
        res = q - fit
        out[0] += float((W * fit**2).sum())
        out[1] += float((W * res**2).sum())
    return out


print(
    "kopt: non-field share of the link patterns (residual after the best site field E = sum w l p / 16; Kelvin's optical "
    "patterns), push p and pair current J, f 0.8 site ceiling, Qd 1e7 (and 1e12 = no plasma)",
    flush=True,
)
for Qd in (10**7, 10**12):
    for pn, pol in POLS.items():
        P = KPs((1024, 1, 1), 1e18, Qd, 0.0)
        klaunch(P, prof, pol, 1.0)
        f0 = split(P.p)
        rows = []
        for _ in range(100):
            P.step()
        a0, b0 = split(P.p)
        rows.append(f"free p {b0 / (a0 + b0):.1e}")
        P.L, P.e0 = 0.8 * 9919, 4 * 0.8 * 9919
        for t in range(1, 201):
            P.step()
            if t in (1, 5, 20, 100, 200):
                a, b = split(P.p)
                c, d = split(P.J)
                rows.append(
                    f"{t}: p {b / (a + b):.1e} J {d / max(c + d, 1e-30):.2f} pairs {P.created:.2e}"
                )
        print(f"  Qd {Qd:.0e} pol {pn}: " + " | ".join(rows), flush=True)
