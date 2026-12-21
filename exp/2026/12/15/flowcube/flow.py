import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "14/jeans"))
from cube import geometry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=26)
    ap.add_argument("--L", default="18,19,21")
    ap.add_argument("--amp", type=float, default=0.5)
    ap.add_argument("--omegas", default="0.9,1.37,2.11")
    ap.add_argument("--patch", type=float, default=4.0)
    ap.add_argument("--sinkpatch", type=float, default=4.0)
    ap.add_argument("--gamma", type=float, default=0.2)
    ap.add_argument("--sinkpos", default="opposite")
    ap.add_argument("--t", type=float, default=3000.0)
    ap.add_argument("--win", type=float, default=300.0)
    ap.add_argument("--dt", type=float, default=0.25)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--srcseed", type=int, default=1)
    ap.add_argument("--save", default="")
    a = ap.parse_args()
    n, dt = a.n, a.dt
    t0 = time.time()
    L = np.array([int(x) for x in a.L.split(",")], float)
    C, bpos, ev, od, ppos = geometry(n)
    CT = C.T.tocsr()
    lo = (n - L) / 2
    hi = lo + L
    ins = lambda p: np.all((p > lo) & (p < hi), axis=1)
    cav = ins(ev) & ins(od)
    frozen = ~cav
    yc, zc = (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2
    near_lo = cav & (bpos[:, 0] - lo[0] < 1.0)
    near_hi = cav & (hi[0] - bpos[:, 0] < 1.0)
    src = np.where(
        near_lo
        & (np.abs(bpos[:, 1] - yc) < a.patch / 2)
        & (np.abs(bpos[:, 2] - zc) < a.patch / 2)
    )[0]
    if a.sinkpos == "opposite":
        snk = np.where(
            near_hi
            & (np.abs(bpos[:, 1] - yc) < a.sinkpatch / 2)
            & (np.abs(bpos[:, 2] - zc) < a.sinkpatch / 2)
        )[0]
    else:
        near_ylo = cav & (bpos[:, 1] - lo[1] < 1.0)
        snk = np.where(
            near_ylo
            & (np.abs(bpos[:, 0] - (lo[0] + 0.75 * L[0])) < a.sinkpatch / 2)
            & (np.abs(bpos[:, 2] - zc) < a.sinkpatch / 2)
        )[0]
    om = np.array([float(x) for x in a.omegas.split(",")])
    sgn = np.random.default_rng(a.srcseed).choice([-1.0, 1.0], len(src))
    rng = np.random.default_rng(a.seed)
    E = np.zeros(C.shape[1])
    B = np.zeros(C.shape[0])
    if a.start > 0:
        pin = ins(ppos)
        E = CT @ np.where(pin, rng.standard_normal(C.shape[0]), 0.0)
        E[frozen] = 0
        for _ in range(8):
            E = E - 0.04 * (CT @ (C @ E))
            E[frozen] = 0
        E *= np.sqrt(2 * a.start / (E @ E))
    blk = np.floor((bpos - lo) / 3).astype(int)
    nb = np.ceil(L / 3).astype(int)
    bid = np.where(cav, (blk[:, 0] * nb[1] + blk[:, 1]) * nb[2] + blk[:, 2], -1)
    nblk = nb.prod()
    print(
        f"flow cube: cavity {L.astype(int).tolist()}, conductor walls, closed; {len(src)} source bonds (x-lo wall, sum of omegas {om.tolist()}, "
        f"amp {a.amp}), {len(snk)} sink bonds ({a.sinkpos}, gamma {a.gamma}); start energy {a.start}, seed {a.seed} | {time.time() - t0:.0f}s",
        flush=True,
    )
    nstep, wst = int(a.t / dt), int(a.win / dt)
    inj = out = 0.0
    tot_in = tot_out = 0.0
    H0 = 0.5 * (E @ E + B @ B) - 0.5 * dt * B @ (C @ E)
    acc = np.zeros(nblk)
    maps = []
    sE = np.zeros_like(E)
    sB = np.zeros_like(B)
    eE = eB = 0.0
    pinB = ins(ppos)
    for s in range(nstep):
        tt = s * dt
        B -= dt * (C @ E)
        E += dt * (CT @ B)
        CB = CT @ B
        d = (
            dt
            * a.amp
            * sgn
            * np.sin(om[:, None] * tt + np.arange(len(om))[:, None]).sum(0)
        )
        inj += E[src] @ d + 0.5 * d @ d - 0.5 * dt * CB[src] @ d
        E[src] += d
        es = E[snk]
        dn = es * (np.exp(-a.gamma * dt) - 1)
        out -= es @ dn + 0.5 * dn @ dn - 0.5 * dt * CB[snk] @ dn
        E[snk] = es + dn
        E[frozen] = 0
        sE += E
        sB += B
        eE += 0.5 * E @ E
        eB += 0.5 * B @ B
        e = E * E
        acc += np.bincount(bid[cav], weights=e[cav], minlength=nblk)
        if (s + 1) % wst == 0:
            m = acc / wst
            maps.append(m)
            cavE = 0.5 * (E @ E + B @ B) - 0.5 * dt * B @ (C @ E)
            tot_in += inj
            tot_out += out
            led = cavE - H0 - (tot_in - tot_out)
            corr = np.corrcoef(maps[-2], m)[0, 1] if len(maps) > 1 else float("nan")
            print(
                f"  t {(s + 1) * dt:6.0f}: cavity energy {cavE:8.2f} | power in {inj / a.win:.4f} out {out / a.win:.4f} | energy map: "
                f"ledger {led:+.1e} | corr with previous window {corr:.4f}, max/mean {m.max() / m.mean():.2f} | {time.time() - t0:.0f}s",
                flush=True,
            )
            mE, mB = sE / wst, sB / wst
            kE, kB = 0.5 * mE @ mE, 0.5 * mB @ mB
            print(
                f"      bond (electric) {eE / wst:8.2f} [steady {kE:7.2f}, oscillating {eE / wst - kE:8.2f}] | loop (magnetic) {eB / wst:8.2f} "
                f"[steady {kB:7.2f}, oscillating {eB / wst - kB:8.2f}] | magnetic share {eB / (eE + eB):.3f}",
                flush=True,
            )
            sE[:] = 0
            sB[:] = 0
            eE = eB = 0.0
            inj = out = 0.0
            acc[:] = 0
    if a.save:
        np.save(a.save, np.array(maps))


if __name__ == "__main__":
    main()
