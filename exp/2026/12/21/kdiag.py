import numpy as np
from sitepairs import POLS, KPs, klaunch

x0 = 700.0
prof = (
    lambda xx: 1.3e5
    * np.exp(-((xx - x0) ** 2) / (2 * 64.0**2))
    * np.cos(2 * np.pi * (xx - x0) / 32)
)


def fresh(pol, L, Qd):
    P = KPs((1024, 1, 1), 1e18, Qd, 0.0)
    klaunch(P, prof, pol, 1.0)
    for _ in range(100):
        P.step()
    P.L, P.e0 = L, 4.0 * L
    return P


L = 0.8 * 9919
print("one creation pass on the same free state (step 100), ceiling 0.8 x site peak:")
for pn, pol in POLS.items():
    P = fresh(pol, L, 10**7)
    h0 = P.H()
    P.site_create()
    print(
        f"  pol {pn}: pairs {P.created:.4e} current {P.kinetic() / h0:.4e} per-link adds {P.per.astype(int)}"
    )
for Qd in (10**7, 10**9, 10**12):
    out = []
    for pn, pol in POLS.items():
        P = fresh(pol, L, Qd)
        h0 = P.H()
        cs = []
        for t in range(1, 201):
            P.step()
            if t in (1, 5, 20, 50, 200):
                cs.append(f"{t}:{P.created:.3e}")
        out.append(f"pol {pn} " + " ".join(cs))
    print(
        f"Qd {Qd:.0e} (plasma response 1/Qd), cumulative pairs at steps after ceiling on: "
        + " | ".join(out),
        flush=True,
    )
