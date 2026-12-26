"""Which combination of a site's P and B the created pairs' absorption follows (bank.py's rule and geometry).

One meeting (no sink), stepped one update at a time. Per site and step: the work the links do on the site's current,
w = V . P / S (the current term of the p update, -pr / S per link, shared to the link's two ends), and the site's
own quantities: P from its 7 links' both ends, B from the 36 triangles it is a vertex of (/ 3), each weighted by the
site's pairs ns. Over the meeting: W_j = sum w, X_k,j = sum ns f_k for f in P^2, B^2, (P.B)^2, |P x B|^2, F^2, G^2.
Report: sum W against the deficit with pairs vs the sink run, and how well each X_k alone (and pairs) predicts W_j
across sites (R^2 of W ~ c X through the origin, and rank correlation).
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../21"))
import bank  # noqa: E402
from cconverge import FWD, MIR  # noqa: E402
from cpppair import CppPair  # noqa: E402
from pol import energy, launch  # noqa: E402

LV = np.array(
    [[1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1], [2, 0, 0], [0, 2, 0], [0, 0, 2]],
    float,
)
W = np.array([3, 3, 3, 3, 1, 1, 1], float)
# the three neighbours (face index, -1 self) whose triangle t has the site as a vertex (PairGeo::VNB)
VNB = [
    [-1, 3, 8],
    [-1, 2, 8],
    [-1, 1, 8],
    [-1, 0, 8],
    [-1, 5, 10],
    [-1, 4, 10],
    [-1, 1, 10],
    [-1, 0, 10],
    [-1, 6, 12],
    [-1, 4, 12],
    [-1, 2, 12],
    [-1, 0, 12],
]


def site_PB(p, C, nb):
    pb = np.stack([p[nb[:, MIR[f]], i] for i, f in enumerate(FWD)], axis=1)
    P = (((p + pb) * W)[:, :, None] * LV[None]).sum(1)
    idx = np.arange(C.shape[0])
    Cs = np.zeros_like(C)
    for t in range(12):
        for f in VNB[t]:
            Cs[:, t] += C[idx if f < 0 else nb[:, f], t]
    return P, Cs @ bank.NT / 3.0


def meeting(r, ampf, pa, pb, ceil, a, track):
    D, nsep, ntot = a.D * r, a.sep * r, a.tot * r
    Qd = int(round(a.Qd0 * ampf)) * r * r
    P0, nx, x0 = launch(r, ampf, pa, pb, D, a.T)
    F = CppPair(nx, a.T, 1e18, Qd, 0.0, n_threads=a.nt, wF=a.wF, wG=a.wG)
    F.from_py(P0)
    x = np.mod(np.rint(np.array(F.al[0].leaf_pos)[:, 0]).astype(int), 2 * nx)
    nb = np.array(F.al.leaf_nb_j(0))
    F.step(nsep)
    keep = (x > x0 - D) & (x < x0 + D)
    st = {k: F.arr(k) * keep[:, None] for k in ["p", "C", "V"]}
    st["ns"] = F.arr("ns")[:, 0] * keep
    Cp = CppPair(
        nx,
        a.T,
        ceil,
        Qd,
        a.rf,
        S=getattr(a, "S", 100),
        n_threads=a.nt,
        wF=a.wF,
        wG=a.wG,
        bq=a.bq,
        Mq=a.Mq,
        kc=True,
    )
    Cp.al.set_pair_state(
        0, *[np.ascontiguousarray(st[k], dtype=np.int64) for k in ["p", "C", "V", "ns"]]
    )
    Cp.x, Cp.nb = x, nb
    if a.sink:
        Cp.al.pair_sink(0, True)
    if a.qB:
        Cp.al.pair_lorentz(0, a.qB)
    L = len(x)
    Wj = np.zeros(L)
    X = np.zeros((6, L))
    nsum = np.zeros(L)
    for _ in range(ntot - nsep):
        Cp.step(1)
        if not track:
            continue
        ns = Cp.arr("ns")[:, 0].astype(float)
        if not ns.any():
            continue
        P, B = site_PB(Cp.arr("p").astype(float), Cp.arr("C").astype(float), nb)
        V = Cp.arr("V").astype(float)
        Wj += (V * P).sum(1) / a.S
        P2, B2, PB = (P**2).sum(1), (B**2).sum(1), (P * B).sum(1)
        PxB2 = P2 * B2 - PB**2
        Fv = (P2 - 8 * B2) / 2
        X += ns[None] * np.stack([P2, B2, PB**2, PxB2, Fv**2, 8 * PB**2])
        nsum += ns
    far, _ = energy(Cp, x0, a.cut * r)
    return far, Wj, X, nsum, Cp.stats()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r", type=int, default=4)
    ap.add_argument("--amps", default="10")
    ap.add_argument("--pairs", default="y:y,y:z")
    ap.add_argument("--tq", type=float, default=0.0)
    ap.add_argument("--aref", type=float, default=10.0)
    ap.add_argument("--bq", type=int, default=1)
    ap.add_argument("--S", type=int, default=100, help="V's resolution (1 / S)")
    ap.add_argument("--Mq", type=int, default=4096)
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
    a.kc, a.sink, a.qB = True, False, 0
    r = a.r
    ref = bank.run(r, a.aref, int(round(a.Qd0 * a.aref)) * r * r, "y", "y", None, 0, a)
    ceil = float(round(ref["pk"]))
    a.qB = int(round(ref["pkB"] / (2 * a.tq))) if a.tq > 0 else 0
    print(
        f"persite r {r} Mq {a.Mq} tq {a.tq:g} (qB {a.qB}) ceil {ceil:.0f}", flush=True
    )
    names = ["P^2", "B^2", "(P.B)^2", "|PxB|^2", "F^2", "G^2", "pairs"]
    for ampf in [float(v) for v in a.amps.split(",")]:
        for pr in a.pairs.split(","):
            pa, pb = pr.split(":")
            t0 = time.time()
            a.sink = True
            far_s, *_ = meeting(r, ampf, pa, pb, ceil, a, False)
            a.sink = False
            far, Wj, X, nsum, s = meeting(r, ampf, pa, pb, ceil, a, True)
            absorbed = far_s - far
            print(
                f"  ampf {ampf:g} {pr}: absorbed by pairs (sink far - far) {absorbed:.4e}, sum V.P / S {Wj.sum():.4e} "
                f"(ratio {Wj.sum() / absorbed:.3f}); current K {s['K']:.4e}; {time.time() - t0:.0f}s",
                flush=True,
            )
            m = nsum > 0
            y = Wj[m]
            ry = np.argsort(np.argsort(y))
            for k, nm in enumerate(names):
                xk = (X[k] if k < 6 else nsum)[m]
                c = (xk @ y) / (xk @ xk)
                R2 = 1 - ((y - c * xk) ** 2).sum() / (y**2).sum()
                rk = np.corrcoef(ry, np.argsort(np.argsort(xk)))[0, 1]
                print(f"    {nm:>8}: R^2 {R2:+.3f}, rank corr {rk:+.3f}", flush=True)
            # two-term fits: second order + one fourth-order term
            for k in [2, 3, 4, 5]:
                A = np.stack([X[0][m], X[k][m]], 1)
                A = A / np.linalg.norm(A, axis=0)
                c, *_ = np.linalg.lstsq(A, y, rcond=None)
                R2 = 1 - ((y - A @ c) ** 2).sum() / (y**2).sum()
                sh = (c[1] * A[:, 1]).sum() / (A @ c).sum()
                print(
                    f"    P^2 + {names[k]:>8}: R^2 {R2:+.3f}, fourth-order share {sh:+.3f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
