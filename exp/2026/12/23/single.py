"""A lone pulse's own invariant and its banked loss, against resolution (bank.py's rule and geometry).

For each r: the free y:y meeting at --aref sets ceil (as bank.py); then one pulse alone at each ampf: its free peak
site invariant (ms) relative to that meeting's, and the far loss under banked creation (with --sink: creation
alone). In the continuum a lone null pulse has F = G = 0; on the substrate the links' P and the triangles' B differ
by their form factors, so a lone pulse's F, G fall with cells per wavelength if that is the source.
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bank  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rs", default="2,4,8")
    ap.add_argument("--amps", default="10,5")
    ap.add_argument("--pols", default="y")
    ap.add_argument("--aref", type=float, default=10.0)
    ap.add_argument("--fc", type=float, default=1.0)
    ap.add_argument("--bq", type=int, default=1)
    ap.add_argument("--Mq", type=int, default=4096)
    ap.add_argument("--kc", action="store_true")
    ap.add_argument("--sink", action="store_true")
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
    a.tq, a.qB = 0.0, 0
    for r in [int(v) for v in a.rs.split(",")]:
        t0 = time.time()
        ref = bank.run(
            r, a.aref, int(round(a.Qd0 * a.aref)) * r * r, "y", "y", None, 0, a
        )
        pk = ref["pk"]
        ceil = float(round(a.fc * pk))
        print(
            f"r {r}: ceil {ceil:.0f} (free y:y meeting peak at ampf {a.aref:g}); {time.time() - t0:.0f}s",
            flush=True,
        )
        for ampf in [float(v) for v in a.amps.split(",")]:
            Qd = int(round(a.Qd0 * ampf)) * r * r
            for pn in a.pols.split(","):
                t1 = time.time()
                f0 = bank.run(r, ampf, Qd, pn, None, None, 0, a)
                f1 = bank.run(r, ampf, Qd, pn, None, ceil, a.bq, a)
                print(
                    f"  r {r} ampf {ampf:g} {pn}: single peak / meeting peak {f0['pk'] / pk:.4f} "
                    f"(/ ampf {f0['pk'] / pk / ampf * a.aref:.4f}); lost {(f0['far'] - f1['far']) / f0['far']:.3e} of out; "
                    f"drawn {f1['drawn'] / f0['far']:.3e}, owed {f1['owed'] / f0['far']:.3e}; pairs {f1['made']}; "
                    f"books {f1['books']:.6f}; {time.time() - t1:.0f}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
