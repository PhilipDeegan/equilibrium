import argparse

import numpy as np
from ehlat import bwd, fwd


def curl_ax(A, ax):
    out = [np.zeros_like(A[0]) for _ in range(3)]
    b, c = (ax + 1) % 3, (ax + 2) % 3
    out[c] = out[c] + fwd(A[b], ax)
    out[b] = out[b] - fwd(A[c], ax)
    return out


def curlT_ax(B, ax):
    out = [np.zeros_like(B[0]) for _ in range(3)]
    b, c = (ax + 1) % 3, (ax + 2) % 3
    out[b] = out[b] + bwd(B[c], ax)
    out[c] = out[c] - bwd(B[b], ax)
    return out


def step(v, B):
    for ax in range(3):
        g = curlT_ax(B, ax)
        v = [v[d] - g[d] for d in range(3)]
        h = curl_ax(v, ax)
        B = [B[d] + h[d] for d in range(3)]
    return v, B


def energy(v, B):
    return 0.5 * sum(
        float((v[d].astype(float) ** 2).sum() + (B[d].astype(float) ** 2).sum())
        for d in range(3)
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=64)
    ap.add_argument("--lam", type=float, default=16.0)
    ap.add_argument("--wid", type=float, default=8.0)
    ap.add_argument("--amp", type=int, default=1000)
    ap.add_argument("--n", type=int, default=24)
    a = ap.parse_args()
    m = a.m
    x = np.arange(m)
    X = np.meshgrid(x, x, x, indexing="ij")
    print(
        f"pairauto: integer bond counts v and loop counts B; per axis in turn v -= (B circulation along that axis), B += (v "
        f"circulation along that axis), unit steps; exactly integer and linear; m {m}",
        flush=True,
    )
    for name, dvec in (("x", (1, 0, 0)), ("xy", (1, 1, 0)), ("xyz", (1, 1, 1))):
        n_ = np.array(dvec, float) / np.linalg.norm(dvec)
        pol = np.cross(n_, (0, 0, 1)) if name != "x" else np.array([0.0, 0.0, 1.0])
        if np.linalg.norm(pol) == 0:
            pol = np.array([0.0, 1.0, 0.0])
        pol = pol / np.linalg.norm(pol)
        c = m / 2
        s = sum((X[i] - c) * n_[i] for i in range(3))
        r2 = sum((X[i] - c) ** 2 for i in range(3))
        env = np.exp(-r2 / (2 * a.wid**2))
        k = 2 * np.pi / a.lam
        v = [
            np.rint(a.amp * pol[d] * env * np.cos(k * s)).astype(np.int64)
            for d in range(3)
        ]
        B = [np.zeros_like(v[0]) for _ in range(3)]
        e0 = energy(v, B)

        def centroid(v, B):
            w = sum(v[d].astype(float) ** 2 for d in range(3)) + sum(
                B[d].astype(float) ** 2 for d in range(3)
            )
            pos = [(w * X[i]).sum() / w.sum() for i in range(3)]
            return np.array(pos)

        p0 = centroid(v, B)
        es = []
        for t in range(a.n):
            v, B = step(v, B)
            es.append(energy(v, B) / e0)
        dv = sum(int(np.abs(v[d]).sum()) for d in range(3))
        w = sum(v[d].astype(float) ** 2 for d in range(3)) + sum(
            B[d].astype(float) ** 2 for d in range(3)
        )
        ahead = w[s > 0].sum() / w.sum()
        u = np.array([(w * (X[i] - c)).sum() / w.sum() for i in range(3)])
        print(
            f"  direction {name}: energy over {a.n} steps min {min(es):.3f} max {max(es):.3f} (start 1); weight ahead of start "
            f"{ahead:.2f}; centroid displacement {np.round(u, 2)} (|.| {np.linalg.norm(u):.2f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
