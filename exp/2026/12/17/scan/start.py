from multiprocessing import Pool
from types import SimpleNamespace

import numpy as np
import scf

ZABS = 6.66e-4


def job(t):
    rc0, A, ell = t
    a = SimpleNamespace(
        ell=ell,
        K0=3.0,
        rc=rc0,
        w=4.0,
        A=A,
        s=2.0,
        mix=0.3,
        it=3000,
        fade=20,
        R0=260.0,
        dr=0.2,
        target=ell / (4 * rc0),
        nmax=12.0,
    )
    r = np.arange(a.dr, a.R0 + 100, a.dr)
    n0 = lambda x: np.interp(x, r, 1 + scf.bg(r, a.K0, a.rc, a.w))
    res = scf.resonances(
        n0, a.ell, a.R0, a.R0 + 100, a.dr, target=a.target, k=12, vec=True
    )
    c = sorted(
        [x for x in res if x["rms"] < 1.5 * a.rc and x["gam"] > -1e-9],
        key=lambda x: x["om"],
    )
    if not c:
        return (rc0, A, ell, "no start state")
    Z = ZABS
    a.rsel = 150.0
    x, h = scf.run(a, 0, 3.0, A, Z)
    if len(h) < 200:
        return (rc0, A, ell, "lost at it %d" % len(h))
    h = np.array(h)
    d = (h[-1, 4] - h[-101, 4]) / 100
    return (
        rc0,
        A,
        ell,
        f"omega {h[-1,2]:.4f} g/w {h[-1,3]:.1e} rms {h[-1,4]:.1f} drift {d:+.4f}/it n_peak {1 + h[-1,5]:.2f} at {h[-1,6]:.1f} omega*rms {h[-1,2] * h[-1,4]:.2f}",
    )


if __name__ == "__main__":
    tasks = [(rc0, 24.0, 11) for rc0 in (30, 40, 50, 60, 75, 90)]
    with Pool(7) as p:
        for rc0, A, ell, s in p.map(job, tasks):
            print(f"start rc {rc0:3} A {A} ell {ell:2}: {s}", flush=True)
