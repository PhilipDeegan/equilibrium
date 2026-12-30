import argparse
import time

import numpy as np

from flips import HEX, Lattice


def classes(lat):
    plaq = np.array(lat.plaq)
    m = lat.m
    used = []
    color = np.full(len(plaq), -1)
    for k, (e1, o1, e2, o2) in enumerate(plaq):
        c = 0
        while True:
            if c == len(used):
                used.append((set(), set()))
            es, os = used[c]
            if e1 not in es and e2 not in es and o1 not in os and o2 not in os:
                es.update((e1, e2))
                os.update((o1, o2))
                color[k] = c
                break
            c += 1
    return [plaq[color == c] for c in range(len(used))]


def sweep(pe, cls):
    flips = 0
    for p in cls:
        e1, o1, e2, o2 = p.T
        a = (pe[e1] == o1) & (pe[e2] == o2)
        b = (pe[e1] == o2) & (pe[e2] == o1)
        pe[e1[a]], pe[e2[a]] = o2[a], o1[a]
        pe[e1[b]], pe[e2[b]] = o1[b], o2[b]
        flips += int(a.sum() + b.sum())
    return flips


def field(lat, pe):
    oc = lat.ev[np.arange(lat.m)]
    o = pe
    q = lat.ev + 0
    vec = np.zeros((lat.m, 3))
    for h in HEX:
        hit = lat.oidx(lat.ev + h) == o
        vec[hit] = h
    return vec.reshape(lat.n, lat.n, lat.n, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--T", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    lat = Lattice(args.n, args.seed)
    cls = classes(lat)
    print(
        f"n={args.n}: {lat.m} pairs, {len(lat.plaq)} plaquettes in {len(cls)} disjoint classes "
        f"(sizes {min(map(len, cls))}-{max(map(len, cls))}); vacuum = random-weight perfect pairing, seed {args.seed}; "
        f"{time.time() - t0:.0f}s",
        flush=True,
    )
    pe = lat.ref.copy()
    start = pe.copy()
    seen = {pe.tobytes(): 0}
    series = []
    fl = []
    for t in range(1, args.T + 1):
        fl.append(sweep(pe, cls))
        series.append(field(lat, pe))
        key = pe.tobytes()
        if key in seen:
            print(
                f"global state recurs: cycle {t} equals cycle {seen[key]} (period {t - seen[key]} sweeps)",
                flush=True,
            )
            break
        seen[key] = t
    fl = np.array(fl)
    print(
        f"flips per sweep: first {fl[:5].tolist()}, mean last 100 {fl[-100:].mean():.1f} of {len(lat.plaq)} plaquettes; "
        f"pairs differing from start {int((pe != start).sum())} of {lat.m}; {time.time() - t0:.0f}s",
        flush=True,
    )
    if len(series) < 64:
        return
    E = np.array(series)
    T = len(E)
    n = args.n
    Ek = np.fft.fft(E[..., 1], axis=1)
    print(
        "transverse field E_y, k along x: power spectrum peak frequency (cycles per sweep) vs k",
        flush=True,
    )
    for kx in range(1, n // 2 + 1):
        s = Ek[:, kx].sum(axis=(1, 2)) if False else Ek[:, kx, :, :].mean(axis=(1, 2))
        x = Ek[:, kx, 0, 0]
        spec = np.zeros(T)
        for j in range(n):
            for l in range(n):
                pass
        sig = np.fft.fft(Ek[:, kx, :, :] - Ek[:, kx, :, :].mean(axis=0), axis=0)
        pw = (np.abs(sig) ** 2).sum(axis=(1, 2))
        f = np.fft.fftfreq(T)
        pos = f > 0
        i = np.argmax(pw[pos])
        frac_static = np.abs(Ek[:, kx]).mean() ** 2
        print(
            f"   k={kx}/{n}: peak f={f[pos][i]:.4f} (power {pw[pos][i]:.1e}, total {pw.sum():.1e}); "
            f"f/k = {f[pos][i] / (kx / n):.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
