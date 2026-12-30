import argparse
import time

import numpy as np
from scipy.sparse import csr_matrix

from flips import Lattice
from plaquette import classes, field


def orient(pe, plaq):
    e1, o1, e2, o2 = plaq.T
    a = (pe[e1] == o1) & (pe[e2] == o2)
    b = (pe[e1] == o2) & (pe[e2] == o1)
    return a.astype(np.int64) - b.astype(np.int64)


def run(lat, cls, plaq, M, mode, T, gate):
    pe = lat.ref.copy()
    phi = np.zeros(len(plaq), np.int64)
    index = {tuple(p): k for k, p in enumerate(plaq.tolist())}
    cls_idx = [np.array([index[tuple(p)] for p in c.tolist()]) for c in cls]
    series, flips = [], []
    for t in range(T):
        nf = 0
        for c, idx in zip(cls, cls_idx):
            e1, o1, e2, o2 = c.T
            go = phi[idx] == gate
            a = go & (pe[e1] == o1) & (pe[e2] == o2)
            b = go & (pe[e1] == o2) & (pe[e2] == o1)
            pe[e1[a]], pe[e2[a]] = o2[a], o1[a]
            pe[e1[b]], pe[e2[b]] = o1[b], o2[b]
            nf += int(a.sum() + b.sum())
        s = orient(pe, plaq)
        if mode == "own":
            F = s
        elif mode == "neighbours":
            F = M @ s
        else:
            F = s + M @ s
        phi = (phi + F) % 4
        flips.append(nf)
        series.append(field(lat, pe)[..., 1])
    return np.array(series), np.array(flips), pe


def analyse(E, n):
    T = len(E)
    f = np.fft.fftfreq(T)
    out = []
    for kx in range(1, n // 2 + 1):
        x = np.fft.fft(E, axis=1)[:, kx]
        x = x - x.mean(0)
        pw = (np.abs(np.fft.fft(x, axis=0)) ** 2).sum(axis=(1, 2))
        pos = f > 0
        i = np.argmax(pw[pos])
        share = pw[pos][i] / pw[pos].sum()
        ac = [
            np.real((x[:-L] * np.conj(x[L:])).sum() / (np.abs(x) ** 2).sum())
            for L in (1, 4, 16)
        ]
        out.append((kx, f[pos][i], share, ac))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--T", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    lat = Lattice(args.n, args.seed)
    cls = classes(lat)
    plaq = np.concatenate(cls)
    P = len(plaq)
    cells = np.concatenate([plaq[:, [0, 2]], plaq[:, [1, 3]] + lat.m], axis=1)
    inc = csr_matrix(
        (np.ones(4 * P), (np.repeat(np.arange(P), 4), cells.ravel())),
        shape=(P, 2 * lat.m),
    )
    M = (inc @ inc.T).tocsr()
    M.setdiag(0)
    M.eliminate_zeros()
    M.data[:] = 1
    print(
        f"n={args.n}: {P} plaquettes, {len(cls)} classes, ~{M.nnz / P:.0f} neighbouring plaquettes each; "
        f"phase per plaquette mod 4, flip when phase == gate; then phase += F(pairing) mod 4 "
        f"(both steps invertible); {time.time() - t0:.0f}s",
        flush=True,
    )
    for mode in ("own", "neighbours", "own+neighbours"):
        for gate in (1, 2):
            E, fl, pe = run(lat, cls, plaq, M, mode, args.T, gate)
            res = analyse(E, args.n)
            print(
                f"F = {mode:15s} gate {gate}: flips/sweep mean {fl[-200:].mean():.0f} "
                f"(first {fl[:4].tolist()}); pairs moved {int((pe != lat.ref).sum())}/{lat.m}",
                flush=True,
            )
            for kx, fpk, share, ac in res:
                print(
                    f"     k={kx}/{args.n}: peak f {fpk:.4f} holding {share:.2f} of power (white ~{2 / args.T:.3f}); "
                    f"f/k {fpk / (kx / args.n):.3f}; autocorr lag 1/4/16 {ac[0]:.2f} {ac[1]:.2f} {ac[2]:.2f}",
                    flush=True,
                )
            print(f"     {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
