import argparse
import time

import numpy as np

from bloch import HEX, bloch, cells
from flips import Lattice
from leapfrog import incidence


def rdiv(x, q):
    return np.floor_divide(2 * x + q, 2 * q)


def mode(lam_cells, plaqs):
    kk = 2 * np.pi / lam_cells
    k = np.array([kk / 2, 0, 0])
    Ck = bloch(k, plaqs)
    w2, V = np.linalg.eigh(Ck.conj().T @ Ck)
    i = int(np.argsort(w2)[2])
    return k, np.sqrt(w2[i]), V[:, i], Ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", type=int, default=8)
    ap.add_argument("--amp", type=float, default=2**20)
    ap.add_argument("--periods", type=int, default=200)
    args = ap.parse_args()
    plaqs = cells()
    print(
        f"single-period periodic box (cube of side lambda), one photon-branch mode along x, integer E and B, "
        f"rounded reversible leapfrog dt = 1/{args.q}, amplitude {args.amp:.0f}",
        flush=True,
    )
    for lam in (4, 6, 8, 12, 16):
        t0 = time.time()
        lat = Lattice(lam, 0)
        C = incidence(lat)
        CT = C.T.tocsr()
        k, w, v, Ck = mode(lam, plaqs)
        pos = lat.ev.astype(float)
        ph = np.exp(1j * (pos @ k))
        Ec = (ph[:, None] * v[None, :]).ravel()
        Bc = C @ Ec / (1j * w)
        E = np.round(args.amp * Ec.real).astype(np.int64)
        B = np.round(args.amp * Bc.real).astype(np.int64)
        E0, B0 = E.copy(), B.copy()
        dt = 1 / args.q
        steps_per_period = 2 * np.pi / w / dt
        energy0 = float((E.astype(float) ** 2).sum() + (B.astype(float) ** 2).sum())
        seen = {E.tobytes() + B.tobytes(): 0}
        rec = None
        switches = 0
        nsteps = int(args.periods * steps_per_period) + 1
        best = (np.inf, 0)
        for s in range(1, nsteps + 1):
            dB = rdiv(C @ E, args.q)
            B = B - dB
            dE = rdiv(CT @ B, args.q)
            E = E + dE
            switches += int(np.count_nonzero(dB) + np.count_nonzero(dE))
            key = E.tobytes() + B.tobytes()
            if key in seen and rec is None:
                rec = (seen[key], s)
            seen[key] = s
            if (
                abs(s / steps_per_period - round(s / steps_per_period))
                < 0.5 / steps_per_period
                and s > 1
            ):
                d = np.abs(E - E0).max() / args.amp
                if round(s / steps_per_period) == 1:
                    best = (d, s)
        energy = float((E.astype(float) ** 2).sum() + (B.astype(float) ** 2).sum())
        Ec_end = E.astype(float) / args.amp
        overlap = np.vdot(Ec, Ec_end + 0j) / np.vdot(Ec, Ec)
        phase_turns = np.angle(overlap) / (2 * np.pi)
        print(
            f"lambda {lam:2d} cells: omega {w:.4f} (omega/k {w / (2 * np.pi / lam):.4f}), steps per period "
            f"{steps_per_period:.2f}; exact recurrence {('at step %d (from %d)' % (rec[1], rec[0])) if rec else 'none'} "
            f"in {nsteps} steps; after 1 period max |E - E0| / amp {best[0]:.2e}; after {args.periods} periods: "
            f"energy ratio {energy / energy0:.6f}, mode overlap |{abs(overlap):.4f}|; "
            f"value changes per period {switches / args.periods:.0f}; {time.time() - t0:.0f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
