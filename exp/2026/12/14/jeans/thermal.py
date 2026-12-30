import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cube import geometry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=26)
    ap.add_argument("--L", default="18,19,21")
    ap.add_argument("--p", type=float, default=2.0)
    ap.add_argument("--gamma", type=float, default=0.02)
    ap.add_argument("--h", type=float, default=1.0)
    ap.add_argument("--wlo", type=float, default=0.3)
    ap.add_argument("--whi", type=float, default=0.6)
    ap.add_argument("--qc", type=float, default=0.3)
    ap.add_argument("--smooth", type=int, default=8)
    ap.add_argument("--t", type=float, default=1200.0)
    ap.add_argument("--win", type=float, default=200.0)
    ap.add_argument("--dt", type=float, default=0.25)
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
    rng = np.random.default_rng(a.seed)
    w0 = rng.uniform(a.wlo, a.whi, K)
    quantum = a.h * w0
    pin = ins(ppos)
    B0 = np.where(pin, rng.standard_normal(C.shape[0]), 0.0)
    E = CT @ B0
    E[frozen] = 0
    for _ in range(a.smooth):
        E = E - 0.04 * (CT @ (C @ E))
        E[frozen] = 0
    E *= np.sqrt(cav.sum() / (E * E).sum())
    B = np.zeros(C.shape[0])
    S = np.zeros(K)
    x = np.zeros(K)
    v = np.zeros(K)
    fires = np.zeros(K, int)

    def ledger():
        return 0.5 * (E @ E + B @ B), S.sum(), 0.5 * (v @ v + (w0 * x) @ (w0 * x))

    tot0 = sum(ledger())
    probes = np.where(cav & ~near)[0][
        rng.choice((cav & ~near).sum(), 256, replace=False)
    ]
    print(
        f"thermal JeansCube (closed): cavity {L.astype(int).tolist()}, {K} wall elements (store -> own cycle), intake |E|^{a.p} x {a.gamma}, "
        f"own rates {a.wlo}-{a.whi}, emission step h x rate (h {a.h}), coupling {a.qc}; seed omega ~0.5-3 | setup {time.time() - t0:.0f}s",
        flush=True,
    )
    nstep = int(a.t / dt)
    wstep = int(a.win / dt)
    rec = []
    edges = np.arange(0, 3.51, 0.25)
    for s in range(nstep):
        B -= dt * (C @ E)
        E += dt * (CT @ B)
        E[frozen] = 0
        Eb = E[el]
        E[el] = Eb - dt * a.qc * v
        v += dt * (a.qc * E[el] - w0**2 * x)
        x += dt * v
        Eb = E[el]
        gain = np.minimum(a.gamma * np.abs(Eb) ** a.p * dt, 0.5 * Eb * Eb)
        E[el] = np.sign(Eb) * np.sqrt(np.maximum(Eb * Eb - 2 * gain, 0))
        S += gain
        go = S >= quantum
        if go.any():
            S[go] -= quantum[go]
            e_osc = 0.5 * (v[go] ** 2 + (w0[go] * x[go]) ** 2) + quantum[go]
            ph = np.arctan2(w0[go] * x[go], v[go])
            amp = np.sqrt(2 * e_osc)
            v[go] = amp * np.cos(ph)
            x[go] = amp * np.sin(ph) / w0[go]
            fires[go] += 1
        rec.append(E[probes].copy())
        if (s + 1) % wstep == 0:
            X = np.array(rec)
            f = np.fft.rfftfreq(len(X), d=dt) * 2 * np.pi
            sp = (
                np.abs(np.fft.rfft(X * np.hanning(len(X))[:, None], axis=0)) ** 2
            ).sum(1)
            band = np.array(
                [
                    sp[(f >= edges[i]) & (f < edges[i + 1])].sum()
                    for i in range(len(edges) - 1)
                ]
            )
            band /= band.sum()
            fe, se, oe = ledger()
            print(
                f"  t {(s + 1) * dt:6.0f}: field {fe:.1f} store {se:.1f} cycles {oe:.1f} (total drift {(fe + se + oe) / tot0 - 1:+.1e}), fires "
                f"{fires.sum()} | spectrum "
                + " ".join(f"{edges[i]:.2f}:{band[i]:.3f}" for i in range(len(band)))
                + f" | {time.time() - t0:.0f}s",
                flush=True,
            )
            rec = []


if __name__ == "__main__":
    main()
