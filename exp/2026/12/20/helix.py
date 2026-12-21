import argparse

import numpy as np
from ehlat import curl
from pairq3 import Field


def helix_A(sh, lam, sig, x0, amp, hand):
    x = np.arange(sh[0], dtype=float)
    env = np.exp(-((x - x0) ** 2) / (2 * sig**2))
    ph = 2 * np.pi * (x - x0) / lam
    Ay = amp * env * np.cos(ph)
    Az = hand * amp * env * np.sin(ph)
    b = lambda f: np.broadcast_to(f[:, None, None], sh).copy()
    return [np.zeros(sh), b(Ay), b(Az)]


def launch(F, A, sign):
    Ai = [np.rint(a).astype(np.int64) for a in A]
    c = curl(Ai)
    F.C = [F.C[d] + c[d] for d in range(3)]
    for d in (1, 2):
        g = np.rint(sign * np.gradient(A[d], axis=0)).astype(np.int64)
        F.np_[d] = F.np_[d] + (g + (g % 2)) // 2
        F.nm[d] = F.nm[d] - (g - (g % 2)) // 2


def turns(py, pz, lo, hi, frac=0.1):
    a = np.hypot(py, pz)
    seg = slice(max(lo, 0), min(hi, len(py)))
    aa = a[seg]
    if aa.max() <= 0:
        return 0.0, 0.0
    ok = aa > frac * aa.max()
    idx = np.nonzero(ok)[0]
    th = np.unwrap(
        np.arctan2(pz[seg][idx[0] : idx[-1] + 1], py[seg][idx[0] : idx[-1] + 1])
    )
    return (th[-1] - th[0]) / (2 * np.pi), float((aa**2).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Lx", type=int, default=1536)
    ap.add_argument("--Lt", type=int, default=4)
    ap.add_argument("--lam", type=float, default=32.0)
    ap.add_argument("--sig", type=float, default=48.0)
    ap.add_argument("--K", type=float, default=1000.0)
    ap.add_argument("--hand", type=int, default=1)
    ap.add_argument("--sign", type=float, default=-1.0)
    ap.add_argument("--slab", default="")
    ap.add_argument("--sigma", type=float, default=0.1)
    ap.add_argument("--cap", type=int, default=-1)
    ap.add_argument("--n", type=int, default=1600)
    a = ap.parse_args()
    sh = (a.Lx, a.Lt, a.Lt)
    x0 = 300
    F = Field(sh, 10**9)
    amp = a.K * a.lam / (2 * np.pi)
    launch(F, helix_A(sh, a.lam, a.sig, x0, amp, a.hand), a.sign)
    s0 = s1 = None
    if a.slab:
        s0, s1 = [int(v) for v in a.slab.split(",")]
        mask = np.zeros(sh, bool)
        mask[s0:s1] = True
        F.carriers(mask, a.sigma, None if a.cap < 0 else a.cap)
    xp = s0 - 10 if s0 is not None else 800
    print(
        f"helix: circularly polarised packet (push vector turns once per {a.lam} sites, hand {a.hand:+d}), envelope sigma "
        f"{a.sig}, peak push ~{a.K:.0f} counts; slab of carriers {a.slab or 'none'} (sigma {a.sigma}, cap "
        f"{a.cap if a.cap >= 0 else 'unlimited'}); turn density = helicity/energy of the plane-averaged push (1.00 = launch "
        f"helix, sign = hand); time-turns = how many turns the push vector makes at a fixed point (probe at {xp}) or the slab "
        f"store vector makes, fractional allowed",
        flush=True,
    )

    def dens(py, pz, lo, hi):
        sl = slice(max(lo, 0), min(hi, len(py)))
        y, z = py[sl], pz[sl]
        e = float((y**2 + z**2).sum())
        h = float((y * np.gradient(z) - z * np.gradient(y)).sum())
        return (h / e) * a.lam / (2 * np.pi) if e > 0 else 0.0, e

    def tturns(seq, frac=0.02):
        st = np.array(seq)
        mag = np.hypot(st[:, 0], st[:, 1])
        if mag.max() <= 0:
            return 0.0
        idx = np.nonzero(mag > frac * mag.max())[0]
        th = np.unwrap(
            np.arctan2(st[idx[0] : idx[-1] + 1, 1], st[idx[0] : idx[-1] + 1, 0])
        )
        return (th[-1] - th[0]) / (2 * np.pi)

    probe, store = [], []
    E0 = None
    for k in range(a.n + 1):
        if k:
            F.step()
        p = F.push()
        py = p[1].mean(axis=(1, 2)).astype(float)
        pz = p[2].mean(axis=(1, 2)).astype(float)
        probe.append((py[xp], pz[xp]))
        if F.car is not None:
            store.append((F.store[1].sum() / a.Lt**2, F.store[2].sum() / a.Lt**2))
        if E0 is None:
            E0 = float((py**2 + pz**2).sum())
        if k % 200 == 0:
            if s0 is None:
                d, e = dens(py, pz, 0, a.Lx)
                print(
                    f"  step {k}: turn density {d:+.4f}, energy {e / E0:.4f}; probe time-turns so far {tturns(probe):+.3f}",
                    flush=True,
                )
            else:
                dr, er = dens(py, pz, 0, s0)
                di, ei = dens(py, pz, s0, s1)
                dt_, et = dens(py, pz, s1, a.Lx)
                line = (
                    f"  step {k}: before slab {er / E0:.3f} (density {dr:+.3f}) | in slab {ei / E0:.3f} | beyond {et / E0:.3f} "
                    f"(density {dt_:+.3f}) | probe time-turns {tturns(probe):+.3f}"
                )
                if store and np.abs(np.array(store)).max() > 0:
                    line += f" | slab store time-turns {tturns(store):+.3f}"
                print(line, flush=True)


if __name__ == "__main__":
    main()
