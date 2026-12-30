import argparse
import time

import numpy as np

from bloch import bloch, cells
from flips import Lattice
from leapfrog import incidence


def rdiv(x, q):
    return np.floor_divide(2 * x + q, 2 * q)


def launch(lat, C, plaqs, abc):
    n = lat.n
    kcell = 2 * np.pi / n * np.array(abc, float)
    k = kcell / 2
    Ck = bloch(k, plaqs)
    w2, V = np.linalg.eigh(Ck.conj().T @ Ck)
    i = int(np.argsort(w2)[2])
    w = np.sqrt(w2[i])
    ph = np.exp(1j * (lat.ev.astype(float) @ k))
    Ec = (ph[:, None] * V[:, i][None, :]).ravel()
    Bc = C @ Ec / (1j * w)
    return Ec, Bc, w, np.linalg.norm(kcell)


def run(lat, C, CT, Ec, Bc, w, amp, q, periods):
    E = np.round(amp * Ec.real).astype(np.int64)
    B = np.round(amp * Bc.real).astype(np.int64)
    e0 = float((E.astype(float) ** 2).sum() + (B.astype(float) ** 2).sum())
    if e0 == 0:
        return None
    dt = 1 / q
    nsteps = int(periods * 2 * np.pi / w / dt)
    norm = np.vdot(Ec, Ec).real
    a = np.empty(nsteps + 1, complex)
    a[0] = np.vdot(Ec, E) / norm / amp
    changes = 0
    for s in range(1, nsteps + 1):
        dB = rdiv(C @ E, q)
        B = B - dB
        dE = rdiv(CT @ B, q)
        E = E + dE
        changes += int(np.count_nonzero(dB) + np.count_nonzero(dE))
        a[s] = np.vdot(Ec, E) / norm / amp
    e1 = float((E.astype(float) ** 2).sum() + (B.astype(float) ** 2).sum())
    ph = np.unwrap(np.angle(a))
    w_meas = abs(np.polyfit(np.arange(nsteps + 1) * dt, ph, 1)[0])
    keep = abs(a[-max(1, nsteps // 10) :]).mean() / abs(a[0])
    return dict(
        w=w_meas, keep=keep, energy=e1 / e0, changes=changes / periods, cells=lat.m
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", type=int, default=8)
    ap.add_argument("--periods", type=int, default=50)
    ap.add_argument("--part", default="both")
    args = ap.parse_args()
    plaqs = cells()
    t0 = time.time()
    if args.part in ("both", "amp"):
        print(
            f"1. amplitude sweep: [100] mode, rounded integer leapfrog dt 1/{args.q}, {args.periods} periods; "
            f"keep = in-mode amplitude at end / start; changes = nonzero value changes per period per even cell",
            flush=True,
        )
        for n in (8, 16):
            lat = Lattice(n, 0)
            C = incidence(lat)
            CT = C.T.tocsr()
            Ec, Bc, w, k = launch(lat, C, plaqs, (1, 0, 0))
            print(f"  lambda {n} cells: exact omega/k {w / k:.4f}", flush=True)
            for amp in (2**20, 2**12, 2**8, 2**6, 2**4, 8, 4, 2, 1):
                r = run(lat, C, CT, Ec, Bc, w, amp, args.q, args.periods)
                if r is None:
                    print(f"    amp {amp:8d}: rounds to zero", flush=True)
                    continue
                print(
                    f"    amp {amp:8d}: omega/k {r['w'] / k:.4f}, keep {r['keep']:.3f}, energy {r['energy']:.3f}, "
                    f"changes/period/cell {r['changes'] / r['cells']:.1f}  {time.time() - t0:.0f}s",
                    flush=True,
                )
    if args.part in ("both", "dir"):
        print(
            "2. directions: modes 2 pi/n (a,b,c) on the periodic cube, amp 2^20",
            flush=True,
        )
        for n in (8, 12, 16):
            lat = Lattice(n, 0)
            C = incidence(lat)
            CT = C.T.tocsr()
            for abc in ((1, 0, 0), (1, 1, 0), (1, 1, 1), (2, 0, 0), (2, 1, 0)):
                Ec, Bc, w, k = launch(lat, C, plaqs, abc)
                r = run(lat, C, CT, Ec, Bc, w, 2**20, args.q, 20)
                lam = 2 * np.pi / k
                print(
                    f"  n {n:2d} {str(abc):10s} lambda {lam:5.2f} cells: exact omega/k {w / k:.4f}, "
                    f"run omega/k {r['w'] / k:.4f}, keep {r['keep']:.3f}  {time.time() - t0:.0f}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
