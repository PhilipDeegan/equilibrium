"""A lone pulse over the pairs a meeting left behind (bank.py's rule and geometry).

For each ampf: run the counter-propagating meeting (--meet, banked creation, --tq force from B), keep the pairs at
its end, then send one pulse (--pols) through those pairs from the start of the rule, against the same pulse with
no pairs placed. Loss = 1 - far out (pairs) / far out (none); with the pairs' extent in cells along x.
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bank  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r", type=int, default=4)
    ap.add_argument("--amps", default="10,5")
    ap.add_argument("--meet", default="y:y")
    ap.add_argument("--pols", default="y,z")
    ap.add_argument("--tq", type=float, default=0.0)
    ap.add_argument("--aref", type=float, default=10.0)
    ap.add_argument("--fc", type=float, default=1.0)
    ap.add_argument("--bq", type=int, default=1)
    ap.add_argument("--S", type=int, default=100, help="V's resolution (1 / S)")
    ap.add_argument("--Mq", type=int, default=256)
    ap.add_argument("--Qd0", type=int, default=80000000)
    ap.add_argument("--rf", type=float, default=0.5)
    ap.add_argument("--D", type=int, default=300)
    ap.add_argument("--sep", type=int, default=300)
    ap.add_argument("--tot", type=int, default=1500)
    ap.add_argument("--cut", type=int, default=96)
    ap.add_argument("--T", type=int, default=2)
    ap.add_argument("--nt", type=int, default=8)
    ap.add_argument("--w", default="4,7")
    a = ap.parse_args()
    a.wF, a.wG = (int(v) for v in a.w.split(","))
    a.kc, a.sink, a.qB = True, False, 0.0
    r = a.r
    t0 = time.time()
    ref = bank.run(r, a.aref, int(round(a.Qd0 * a.aref)) * r * r, "y", "y", None, 0, a)
    ceil = float(round(a.fc * ref["pk"]))
    a.qB = int(round(ref["pkB"] / (2 * a.tq))) if a.tq > 0 else 0
    print(
        f"lone r {r} w {a.wF}:{a.wG} Mq {a.Mq} kc 1 tq {a.tq:g} (qB {a.qB:.4g}): ceil {ceil:.0f}; pairs from a "
        f"{a.meet} meeting; {time.time() - t0:.0f}s",
        flush=True,
    )
    ma, mb = a.meet.split(":")
    for ampf in [float(v) for v in a.amps.split(",")]:
        Qd = int(round(a.Qd0 * ampf)) * r * r
        t1 = time.time()
        m = bank.run(r, ampf, Qd, ma, mb, ceil, a.bq, a, ret=True)
        ns = m["ns"]
        x = m["x"] if "x" in m else None
        occ = ns > 0
        print(
            f"  ampf {ampf:g}: meeting left {int(ns.sum())} pairs at {int(occ.sum())} sites",
            flush=True,
        )
        for pn in a.pols.split(","):
            f0 = bank.run(r, ampf, Qd, pn, None, ceil, a.bq, a)
            f1 = bank.run(r, ampf, Qd, pn, None, ceil, a.bq, a, seed_ns=ns, ret=True)
            print(
                f"    lone {pn}: far out with pairs / none {f1['far'] / f0['far']:.6f} (loss "
                f"{1 - f1['far'] / f0['far']:.3e}); pairs after {int(f1['ns'].sum())} (none placed: {f0['made']} made); current K "
                f"{f1['K'] / f0['far']:.3e}; books {f1['books']:.6f}; {time.time() - t1:.0f}s",
                flush=True,
            )
        if x is not None and occ.any():
            o = np.argsort(x[occ])
            c = np.cumsum(ns[occ][o]) / ns.sum()
            xs = x[occ][o]
            lo, hi = xs[np.searchsorted(c, 0.05)], xs[np.searchsorted(c, 0.95)]
            print(
                f"    pairs' extent along x (90 % of them): {hi - lo} cells ({lo}..{hi}, x0 {r * 640})",
                flush=True,
            )


if __name__ == "__main__":
    main()
