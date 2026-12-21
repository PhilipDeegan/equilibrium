from multiprocessing import Pool
from types import SimpleNamespace

import numpy as np
import scf

ZABS = 6.66e-4


def job(t):
    rc0, A, j, nm = t
    a = SimpleNamespace(
        ell=11,
        K0=3.0,
        rc=rc0,
        w=4.0,
        A=A,
        s=2.0,
        mix=0.3,
        it=3000,
        fade=20,
        R0=300.0,
        dr=0.2,
        target=11 / (4 * rc0),
        nmax=nm,
    )
    a.rsel = 180.0
    x, h = scf.run(a, j, 3.0, A, ZABS)
    if len(h) < 200:
        return (rc0, A, j, nm, "lost at it %d" % len(h))
    h = np.array(h)
    d = (h[-1, 4] - h[-101, 4]) / 100
    st = "collapsed" if h[-1, 6] < 10 else ""
    return (
        rc0,
        A,
        j,
        nm,
        f"omega {h[-1,2]:.4f} g/w {h[-1,3]:.1e} rms {h[-1,4]:.1f} drift {d:+.4f} n_peak {1 + h[-1,5]:.2f} at {h[-1,6]:.1f} {st}",
    )


if __name__ == "__main__":
    tasks = (
        [(60, 24.0, j, 12.0) for j in (1, 2, 3)]
        + [(r0, A, 0, 12.0) for A in (12.0, 48.0, 96.0) for r0 in (60, 90)]
        + [(60, 24.0, 0, nm) for nm in (8.0, 16.0)]
    )
    with Pool(7) as p:
        for rc0, A, j, nm, s in p.map(job, tasks):
            print(f"start rc {rc0:3} state {j} A {A:5} cap {nm:4}: {s}", flush=True)
