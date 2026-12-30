import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cube import geometry

M = 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--sponge", type=float, default=6.0)
    ap.add_argument("--omega", type=float, default=1.0)
    ap.add_argument("--amp", type=float, default=0.3)
    ap.add_argument("--beam", type=float, default=5.0)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--h", type=float, default=0.05)
    ap.add_argument("--cap", type=float, default=1.0)
    ap.add_argument("--fill", type=float, default=0.0)
    ap.add_argument("--fp", type=float, default=0.25)
    ap.add_argument("--sig", type=float, default=0.08)
    ap.add_argument("--wlo", type=float, default=0.3)
    ap.add_argument("--whi", type=float, default=0.6)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--t", type=float, default=600.0)
    ap.add_argument("--dt", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    n, dt = a.n, a.dt
    t0 = time.time()
    C, bpos, ev, od, ppos = geometry(n)
    CT = C.T.tocsr()
    dist = lambda p: np.min(np.minimum(p, n - p), axis=1)
    db = np.exp(-0.5 * np.clip((a.sponge - dist(bpos)) / a.sponge, 0, 1) ** 2 * dt)
    dpl = np.exp(-0.5 * np.clip((a.sponge - dist(ppos)) / a.sponge, 0, 1) ** 2 * dt)
    inner = dist(bpos) > a.sponge
    xs, xw = a.sponge + 3, n - a.sponge - 5
    src = inner & (np.abs(bpos[:, 0] - xs) < 0.3)
    yz = bpos[:, 1:] - n / 2
    prof = np.exp(-0.5 * (yz**2).sum(1) / a.beam**2)
    el = np.where(inner & (bpos[:, 0] >= xw) & (bpos[:, 0] < xw + 1))[0]
    K = len(el)
    rng = np.random.default_rng(a.seed)
    w0 = rng.uniform(a.wlo, a.whi, K)
    lines = w0[:, None] * np.arange(1, M + 1)
    reso = np.exp(-0.5 * ((a.omega - lines) / a.sig) ** 2).max(1)
    U = rng.exponential(a.fill * a.cap, K) if a.fill > 0 else np.zeros(K)
    U = np.minimum(U, a.cap)
    lam = 2 * np.pi * np.sqrt(1.5) / a.omega
    R = a.fp * lam
    P = bpos[el]
    tree = cKDTree(P)
    rows, cols = [], []
    for j, nb in enumerate(tree.query_ball_point(P, R)):
        rows += [j] * len(nb)
        cols += nb
    D = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(K, K))
    deg = np.asarray(D.sum(1)).ravel()
    q = a.h * a.omega
    pend = np.zeros(K)
    E = np.zeros(C.shape[1])
    B = np.zeros(C.shape[0])
    inj = taken = 0.0
    wins, win_r, win_head, pop_head = 0, [], [], []
    core = (reso > 0.5) & (np.linalg.norm(P[:, 1:] - n / 2, axis=1) < a.beam)
    print(
        f"ensemble wall: box {n}^3, {K} electrons (own rates {a.wlo}-{a.whi}, lines 1-{M}x, width {a.sig}), drive omega {a.omega} "
        f"(lambda {lam:.1f}), footprint radius {R:.2f} (~{deg.mean():.0f} electrons), quantum {q:.3f}, cap {a.cap}, start fill {a.fill} "
        f"| setup {time.time() - t0:.0f}s",
        flush=True,
    )
    nstep = int(a.t / dt)
    for s in range(nstep):
        B -= dt * (C @ E)
        B *= dpl
        e_src = E[src].copy()
        ramp = min(1.0, s * dt / 50.0)
        E += dt * (CT @ B)
        e_pre = E[src].copy()
        E[src] += dt * a.amp * ramp * np.sin(a.omega * s * dt) * prof[src]
        inj += 0.5 * (E[src] @ E[src] - e_pre @ e_pre)
        E *= db
        Eb = E[el]
        will = np.clip(1 - U / a.cap, 0, 1) * reso
        local = (D @ will) / deg
        take = np.minimum(a.gamma * dt * Eb * Eb * local, 0.5 * Eb * Eb)
        E[el] = np.sign(Eb) * np.sqrt(Eb * Eb - 2 * take)
        pend += take
        taken += take.sum()
        if s % a.every == 0:
            for _ in range(200):
                pool = D @ pend
                j = int(np.argmax(pool))
                if pool[j] < q:
                    break
                mem = D.indices[D.indptr[j] : D.indptr[j + 1]]
                wgt = pend[mem]
                cen = (P[mem] * wgt[:, None]).sum(0) / wgt.sum()
                rc = np.linalg.norm(P[mem] - cen, axis=1)
                score = (
                    np.clip(1 - U[mem] / a.cap, 0, 1)
                    * reso[mem]
                    * np.exp(-0.5 * (rc / (R / 2)) ** 2)
                )
                if score.max() <= 0:
                    break
                k = mem[int(np.argmax(score))]
                if U[k] + q > a.cap:
                    break
                pend[mem] -= q * wgt / wgt.sum()
                U[k] += q
                wins += 1
                win_r.append(rc[int(np.argmax(score))] / R)
                win_head.append(1 - (U[k] - q) / a.cap)
        if (s + 1) % int(100 / dt) == 0:
            pop_head.append(1 - U / a.cap)
            hist = np.histogram(U / q, bins=[0, 1, 2, 3, 4, 6, 8, 12, 16, 1e9])[0]
            print(
                f"  t {(s + 1) * dt:5.0f}: taken {taken:.2f} ({wins} quanta placed, pending {pend.sum():.3f}) | mean content {U.mean() / q:.2f} q "
                f"| absorbed/injected {taken / max(inj, 1e-12):.3f} | resonant beam-core electrons ({core.sum()}) histogram 0..10+ q: "
                f"{np.bincount(np.minimum(np.round(U[core] / q).astype(int), 10), minlength=11).tolist()} | all (quanta 0,1,2,3,4-5,6-7,8-11,12-15,16+): {hist.tolist()} | {time.time() - t0:.0f}s",
                flush=True,
            )
    wr = np.array(win_r)
    print(
        f"  winners: {wins}; distance from footprint centre / R: "
        + " ".join(
            f"{x:.2f}"
            for x in np.histogram(wr, bins=[0, 0.2, 0.4, 0.6, 0.8, 1.01])[0]
            / max(len(wr), 1)
        )
        + f" | electrons in those rings (uniform disk): 0.04 0.12 0.20 0.28 0.36",
        flush=True,
    )
    wh = np.array(win_head)
    print(
        f"  winners' headroom at uptake mean {wh.mean():.3f} vs population mean at end {pop_head[-1].mean():.3f}; resonance mean "
        f"{reso.mean():.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
