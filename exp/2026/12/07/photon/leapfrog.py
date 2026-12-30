import argparse
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh

from flips import HEX, Lattice


def incidence(lat):
    plaq = np.array(lat.plaq)
    hexidx = {}
    for i in range(lat.m):
        for d, h in enumerate(HEX):
            hexidx[(i, int(lat.onb[i, d]))] = i * 8 + d
    rows, cols, vals = [], [], []
    for k, (e1, o1, e2, o2) in enumerate(plaq.tolist()):
        for (e, o), s in (((e1, o1), 1), ((e2, o1), -1), ((e2, o2), 1), ((e1, o2), -1)):
            rows.append(k)
            cols.append(hexidx[(e, o)])
            vals.append(s)
    return csr_matrix((vals, (rows, cols)), shape=(len(plaq), lat.m * 8)).astype(
        np.int64
    )


def site_field(lat, E):
    v = E.reshape(lat.m, 8).astype(float) @ np.array(HEX, float)
    return v.reshape(lat.n, lat.n, lat.n, 3)


def spectrum(series, n):
    S = np.array(series)
    T = len(S)
    f = np.fft.fftfreq(T)
    rows = []
    for kx in range(1, n // 2 + 1):
        x = np.fft.fft(S, axis=1)[:, kx]
        x = x - x.mean(0)
        pw = (np.abs(np.fft.fft(x, axis=0)) ** 2).sum(axis=(1, 2))
        pos = f > 0
        i = np.argmax(pw[pos])
        rows.append((kx, f[pos][i], pw[pos][i] / pw[pos].sum()))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--T", type=int, default=512)
    args = ap.parse_args()
    t0 = time.time()
    lat = Lattice(args.n, 0)
    C = incidence(lat)
    CT = C.T.tocsr()
    lam = eigsh((CT @ C).astype(float), k=1, return_eigenvectors=False)[0]
    print(
        f"n={args.n}: {C.shape[1]} bonds, {C.shape[0]} plaquettes; max eigenvalue of curl^T curl {lam:.1f} "
        f"(leapfrog stable for dt < {2 / np.sqrt(lam):.3f}); {time.time() - t0:.0f}s",
        flush=True,
    )
    E0 = np.zeros(C.shape[1], np.int64)
    for i in range(lat.m):
        d = int(np.flatnonzero(lat.onb[i] == lat.ref[i])[0])
        E0[i * 8 + d] = 1
    for name, dt, mod in (
        ("real, dt 0.25", 0.25, None),
        ("real, dt 1 (integer step)", 1.0, None),
        ("integers mod 4", 1, 4),
        ("integers mod 2^20", 1, 1 << 20),
    ):
        E = E0.astype(float if mod is None else np.int64)
        B = np.zeros(C.shape[0], E.dtype)
        series = []
        for t in range(args.T):
            if mod is None:
                B = B - dt * (C @ E)
                E = E + dt * (CT @ B)
            else:
                B = (B - C @ E) % mod
                E = (E + CT @ B) % mod
            Ev = E.astype(float)
            if mod is not None:
                Ev = np.where(Ev > mod / 2, Ev - mod, Ev)
            series.append(site_field(lat, Ev)[..., 1])
        amp = np.abs(np.array(series[-50:])).max()
        rows = spectrum(series, args.n)
        print(f"{name}: max |E_y| last 50 {amp:.3g}", flush=True)
        for kx, fp, share in rows:
            kk = 2 * np.pi * kx / args.n
            print(
                f"     k={kx}/{args.n}: peak f {fp:.4f} per step holding {share:.2f}; "
                f"omega/(k dt) = {2 * np.pi * fp / (kk * dt):.3f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
