from multiprocessing import Pool
from types import SimpleNamespace

import numpy as np
import scf


def job(t):
    A, nm = t
    a = SimpleNamespace(
        ell=11,
        K0=3.0,
        rc=40.0,
        w=4.0,
        A=A,
        s=2.0,
        mix=0.3,
        it=500,
        fade=20,
        R0=220.0,
        dr=0.2,
        target=0.08,
        nmax=nm,
    )
    r = np.arange(a.dr, a.R0 + 100, a.dr)
    n0 = lambda x: np.interp(x, r, 1 + scf.bg(r, a.K0, a.rc, a.w))
    res = scf.resonances(
        n0, a.ell, a.R0, a.R0 + 100, a.dr, target=a.target, k=12, vec=True
    )
    g = sorted(
        [x for x in res if x["rms"] < 1.5 * a.rc and x["gam"] > -1e-9],
        key=lambda x: x["om"],
    )[0]
    scf.Z = None
    Z = scf.smooth(g["rho"], a.dr, a.s).max()
    a.rsel = 80.0
    x, h = scf.run(a, 0, 3.0, A, Z)
    if len(h) < 120:
        return (A, nm, "lost at it %d" % len(h))
    h = np.array(h)
    d = (h[-1, 4] - h[-101, 4]) / 100
    return (
        A,
        nm,
        f"it {int(h[-1,0])}: omega {h[-1,2]:.4f} g/w {h[-1,3]:.1e} rms {h[-1,4]:.1f} drift {d:+.4f}/it dn max {h[-1,5]:.2f} at {h[-1,6]:.1f}",
    )


if __name__ == "__main__":
    tasks = [(A, nm) for nm in (4, 6, 8, 12) for A in (6, 10, 16, 24, 40)]
    with Pool(6) as p:
        for A, nm, s in p.map(job, tasks):
            print(f"nmax {nm:3} A {A:3}: {s}", flush=True)
