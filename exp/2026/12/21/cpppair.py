import argparse
import time

import numpy as np
from sitevec import KV, POLS, klaunch

from equilibrium import lattice as _lat


class CppPair:
    def __init__(
        self,
        nx,
        T,
        ceil,
        Qd,
        rf,
        S=100,
        n_threads=8,
        Mq=1,
        band=0.0,
        seed=0,
        iD=0,
        kc=False,
        wF=0,
        wG=0,
        bq=0,
        Tz=None,
    ):
        self.nx, self.T = nx, T
        Tz = T if Tz is None else Tz
        self.Tz = Tz
        al = _lat.continuous.AdaptiveLattice()
        _lat.continuous.build_bcc_box_periodic(
            al[0], 2 * nx, 2 * T, 2 * Tz, d1=np.sqrt(3.0)
        )
        al.rebuild(0)
        al.set_n_threads(n_threads)
        al.set_pair(
            0,
            float(ceil),
            int(Qd),
            int(S),
            float(rf),
            int(Mq),
            float(band),
            int(seed),
            int(iD),
            bool(kc),
            int(wF),
            int(wG),
            int(bq),
        )
        self.Mq = Mq
        self.al = al
        pos = np.rint(np.array(al[0].leaf_pos)).astype(int)
        x = np.mod(pos[:, 0], 2 * nx)
        y = np.mod(pos[:, 1], 2 * T)
        z = np.mod(pos[:, 2], 2 * Tz)
        self.s = x & 1
        self.ix, self.iy, self.iz = x >> 1, y >> 1, z >> 1
        self.N = len(pos)

    def from_py(self, P):
        p = np.zeros((self.N, 7), dtype=np.int64)
        C = np.zeros((self.N, 12), dtype=np.int64)
        V = np.zeros((self.N, 3), dtype=np.int64)
        ns = np.zeros(self.N, dtype=np.int64)
        for s in range(2):
            m = self.s == s
            idx = (self.ix[m], self.iy[m], self.iz[m])
            p[m] = P.p[s][(slice(None),) + idx].T
            C[m] = P.C[s][(slice(None),) + idx].T
            V[m] = P.V[s][(slice(None),) + idx].T
            ns[m] = P.ns[s][idx]
        self.al.set_pair_state(0, p, C, V, ns)

    def arr(self, name):
        return np.array(self.al.pair_array(0, name))

    def to_py_layout(self, name, P):
        a = self.arr(name)
        ref = getattr(P, name)
        out = [np.zeros_like(ref[s]) for s in range(2)]
        for s in range(2):
            m = self.s == s
            idx = (self.ix[m], self.iy[m], self.iz[m])
            if name == "ns":
                out[s][idx] = a[m, 0]
            else:
                out[s][(slice(None),) + idx] = a[m].T
        return out

    def stats(self):
        H, K, rest, lost, created, t = self.al.pair_stats(0)
        return dict(
            H=H, K=K, rest=rest, lost=lost, created=created, t=t, books=H + rest + lost
        )

    def step(self, n=1):
        self.al.step_pair(0, n)


def compare(nx, lam, f, rf, Qd, steps, pol):
    T = 2
    x0 = float(nx)
    prof = (
        lambda xx: 1.3e5
        * (lam / 32)
        * np.exp(-((xx - x0) ** 2) / (2 * (2 * lam) ** 2))
        * np.cos(2 * np.pi * (xx - x0) / lam)
    )
    P0 = KV((nx, T, T), 1e18, Qd, 0.0)
    klaunch(P0, prof, POLS[pol], 1.0)
    for _ in range(50):
        P0.step()
    from sitevec import LINKS, W, shift

    q = [W * P0.p[s].astype(float) ** 2 for s in range(2)]
    pk = 0.0
    for s in range(2):
        m2 = q[s].sum(axis=0)
        for i in range(7):
            m2 = m2 + shift([q[0][i], q[1][i]], s, -LINKS[i])
        pk = max(pk, float(np.sqrt(m2 / 32).max()))
    ceil = f * pk
    P = KV((nx, T, T), ceil, Qd, rf)
    klaunch(P, prof, POLS[pol], 1.0)
    Cp = CppPair(nx, T, ceil, Qd, rf)
    Cp.from_py(P)
    B0p = P.books()
    B0c = Cp.stats()["books"]
    rows = []
    tp = tc = 0.0
    done = 0
    for mark in steps:
        t1 = time.time()
        for _ in range(mark - done):
            P.step()
        tp += time.time() - t1
        t1 = time.time()
        Cp.step(mark - done)
        tc += time.time() - t1
        done = mark
        diffs = {}
        for name in ("p", "C", "V", "ns"):
            a = Cp.to_py_layout(name, P)
            b = getattr(P, name)
            diffs[name] = sum(int((a[s] != b[s]).sum()) for s in range(2))
        st = Cp.stats()
        rows.append(
            f"step {mark}: mismatched entries p {diffs['p']} C {diffs['C']} V {diffs['V']} ns {diffs['ns']}; books py "
            f"{P.books() / B0p:.8f} cpp {st['books'] / B0c:.8f}; pairs py {P.created} cpp {st['created']}"
        )
    print(
        f"cpppair compare nx {nx} lam {lam} f {f} rf {rf} Qd {Qd} pol {pol}: python {tp:.1f}s, C++ {tc:.2f}s (x{tp / max(tc, 1e-9):.0f})",
        flush=True,
    )
    for r in rows:
        print("  " + r, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int, default=640)
    ap.add_argument("--lam", type=float, default=16.0)
    ap.add_argument("--f", type=float, default=0.8)
    ap.add_argument("--rf", type=float, default=0.5)
    ap.add_argument("--Qd", type=int, default=80000000)
    ap.add_argument("--steps", default="1,10,100,600,1200")
    ap.add_argument("--pol", default="yz")
    a = ap.parse_args()
    compare(a.nx, a.lam, a.f, a.rf, a.Qd, [int(v) for v in a.steps.split(",")], a.pol)


if __name__ == "__main__":
    main()
