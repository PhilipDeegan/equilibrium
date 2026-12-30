import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cube import geometry

M = 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=26)
    ap.add_argument("--L", default="18,19,21")
    ap.add_argument("--h", type=float, default=1.0)
    ap.add_argument("--cap", type=float, default=3.0)
    ap.add_argument("--eta", type=float, default=0.005)
    ap.add_argument("--kappa", type=float, default=0.05)
    ap.add_argument("--theta", type=float, default=0.5)
    ap.add_argument("--wlo", type=float, default=0.3)
    ap.add_argument("--whi", type=float, default=0.6)
    ap.add_argument("--qc", type=float, default=0.3)
    ap.add_argument("--etot", type=float, default=20000.0)
    ap.add_argument("--wallshare", type=float, default=0.0)
    ap.add_argument("--t", type=float, default=4000.0)
    ap.add_argument("--win", type=float, default=250.0)
    ap.add_argument("--dt", type=float, default=0.25)
    ap.add_argument("--N", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    n, dt = a.n, a.dt
    L = np.array([int(x) for x in a.L.split(",")], float)
    t0 = time.time()
    C, bpos, ev, od, ppos = geometry(n)
    CT = C.T.tocsr()
    lo = (n - L) / 2
    hi = lo + L
    ins = lambda p: np.all((p > lo) & (p < hi), axis=1)
    cav = ins(ev) & ins(od)
    frozen = ~cav
    near = cav & np.any((bpos - lo < 1.5) | (hi - bpos < 1.5), axis=1)
    el = np.where(near)[0]
    K = len(el)
    pairs = np.array(sorted(cKDTree(bpos[el]).query_pairs(0.8)))
    rng = np.random.default_rng(a.seed)
    w0 = rng.uniform(a.wlo, a.whi, K)
    rates = w0[:, None] * np.arange(1, M + 1)[None, :]
    pin = ins(ppos)
    E = CT @ np.where(pin, rng.standard_normal(C.shape[0]), 0.0)
    E[frozen] = 0
    for _ in range(8):
        E = E - 0.04 * (CT @ (C @ E))
        E[frozen] = 0
    B = np.zeros(C.shape[0])
    for _ in range(40):
        B -= dt * (C @ E)
        E += dt * (CT @ B)
        E[frozen] = 0
    fe0 = a.etot * (1 - a.wallshare)
    sc = np.sqrt(fe0 / (0.5 * (E @ E + B @ B))) if fe0 > 0 else 0.0
    E *= sc
    B *= sc
    S = np.zeros(K)
    x = np.zeros((K, M))
    v = np.zeros((K, M))
    if a.wallshare > 0:
        ew = rng.uniform(0.5, 1.5, (K, M))
        ew *= a.etot * a.wallshare / ew.sum()
        ph = rng.uniform(0, 2 * np.pi, (K, M))
        v = np.sqrt(2 * ew) * np.cos(ph)
        x = np.sqrt(2 * ew) * np.sin(ph) / rates
    period = a.N * 2 * np.pi / w0
    nextfire = rng.uniform(0, 1, K) * period

    def cyc(x, v, Eel):
        return 0.5 * (v * v + (rates * x) ** 2 - dt * rates**2 * x * v).sum(
            1
        ) - 0.5 * dt * a.qc * Eel * v.sum(1)

    def cyc_rows(x, v, Eel, rows):
        rr = rates[rows]
        return 0.5 * (v * v + (rr * x) ** 2 - dt * rr**2 * x * v).sum(
            1
        ) - 0.5 * dt * a.qc * Eel * v.sum(1)

    def parts():
        return (
            0.5 * (E @ E + B @ B) - 0.5 * dt * B @ (C @ E),
            S.sum(),
            cyc(x, v, E[el]).sum(),
        )

    tot0 = sum(parts())
    probes = np.where(cav & ~near)[0][
        rng.choice((cav & ~near).sum(), 256, replace=False)
    ]
    print(
        f"thermal JeansCube 3e (clock-triggered, exact ledger) (closed): {K} elements, intake ONLY through own cycles (1-{M} x rate {a.wlo}-{a.whi}, coupling {a.qc}); "
        f"cycles drain {a.eta}/time into a store (cap {a.cap}), every {a.N:g} own cycles the store fires ONE packet, the largest affordable h m w0 (m<=4); "
        f"neighbour exchange {a.kappa} above {a.theta} cap; total {tot0:.0f}, walls hold {a.wallshare:.0%} at start",
        flush=True,
    )
    edges = np.array([0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5])
    rec = []
    for s in range(int(a.t / dt)):
        B -= dt * (C @ E)
        E += dt * (CT @ B)
        E[frozen] = 0
        E[el] -= dt * a.qc * v.sum(1)
        v += dt * (a.qc * E[el][:, None] - rates**2 * x)
        x += dt * v
        Eel = E[el]
        before = cyc(x, v, Eel)
        eo = 0.5 * (v * v + (rates * x) ** 2)
        room = np.clip(a.cap - S, 0, None)
        take = np.minimum(a.eta * dt * eo, (room / M)[:, None])
        f = np.sqrt(np.clip(1 - take / np.maximum(eo, 1e-300), 0, 1))
        v *= f
        x *= f
        S += before - cyc(x, v, Eel)
        tnow = (s + 1) * dt
        due = np.where(tnow >= nextfire)[0]
        nextfire[due] += period[due]
        afford = np.floor(S[due] / (a.h * w0[due])).astype(int)
        go = due[afford >= 1]
        if len(go):
            mm = np.minimum(afford[afford >= 1], M) - 1
            r = rates[go, mm]
            q = a.h * r
            e = 0.5 * (v[go, mm] ** 2 + (r * x[go, mm]) ** 2) + q
            ph = np.arctan2(r * x[go, mm], v[go, mm])
            amp = np.sqrt(2 * e)
            xn, vn = x[go].copy(), v[go].copy()
            vn[np.arange(len(go)), mm] = amp * np.cos(ph)
            xn[np.arange(len(go)), mm] = amp * np.sin(ph) / r
            Eg = Eel[go]
            cost = cyc_rows(xn, vn, Eg, go) - cyc_rows(x[go], v[go], Eg, go)
            ok = (cost > 0) & (cost <= S[go])
            g = go[ok]
            S[g] -= cost[ok]
            x[g] = xn[ok]
            v[g] = vn[ok]
        U = S + 0.5 * (v * v + (rates * x) ** 2).sum(1)
        i, j = pairs[:, 0], pairs[:, 1]
        open_ = np.maximum(U[i], U[j]) > a.theta * a.cap
        fl = np.clip(
            a.kappa * dt * (S[i] - S[j]) * open_,
            -0.5 * np.abs(S[i] - S[j]),
            0.5 * np.abs(S[i] - S[j]),
        )
        np.add.at(S, i, -fl)
        np.add.at(S, j, fl)
        rec.append(E[probes].copy())
        if (s + 1) % int(a.win / dt) == 0:
            X = np.array(rec)
            fr = np.fft.rfftfreq(len(X), d=dt) * 2 * np.pi
            sp = (
                np.abs(np.fft.rfft(X * np.hanning(len(X))[:, None], axis=0)) ** 2
            ).sum(1)
            band = np.array(
                [
                    sp[(fr >= edges[k]) & (fr < edges[k + 1])].sum()
                    for k in range(len(edges) - 1)
                ]
            )
            wm = (fr * sp).sum() / sp.sum()
            band /= max(band.sum(), 1e-300)
            fe, se, oe = parts()
            print(
                f"  t {(s + 1) * dt:6.0f}: field {fe:8.1f} store {se:8.1f} cycles {oe:8.1f} (drift {(fe + se + oe) / tot0 - 1:+.1e}) "
                f"| mean omega {wm:.2f} | spectrum "
                + " ".join(f"{edges[k]:.2f}:{band[k]:.3f}" for k in range(len(band)))
                + f" | {time.time() - t0:.0f}s",
                flush=True,
            )
            rec = []


if __name__ == "__main__":
    main()
