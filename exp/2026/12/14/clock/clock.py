import argparse
import time

import numba as nb
import numpy as np


def sheet(R):
    pts = []
    for i in range(-2 * R, 2 * R + 1):
        for j in range(-2 * R, 2 * R + 1):
            p = (i + 0.5 * j, j * np.sqrt(3) / 2)
            if np.hypot(*p) <= R:
                pts.append(p)
    P = np.array(pts)
    d = np.linalg.norm(P[:, None] - P[None], axis=2)
    nbr = -np.ones((len(P), 12), np.int64)
    for k in range(len(P)):
        js = np.where((d[k] > 0.5) & (d[k] < 1.8))[0]
        nbr[k, : len(js)] = js
    return P, nbr


@nb.njit(cache=True)
def run(
    nbr,
    cap,
    n,
    drive_at,
    drive_every,
    ticks,
    box_cost,
    box_cap,
    box_back,
    seed,
    rec_from,
    edge_cost,
    local_leak,
):
    np.random.seed(seed)
    K = len(n)
    B = 0
    out_emit = np.zeros(K, np.int64)
    out_edge = np.zeros(K, np.int64)
    hist = np.zeros(cap + 1, np.int64)
    injected = 0
    order = np.arange(K)
    bl = np.zeros(K)
    for t in range(ticks):
        if t % drive_every == 0:
            for c in drive_at:
                if n[c] < cap:
                    n[c] += 1
                    injected += 1
        if box_back > 0 and B > 0:
            for _ in range(min(B, box_back)):
                cb = box_cost * box_cap / max(box_cap - B, 1)
                best, bc = -1, 1e300
                for k in range(K):
                    if n[k] < cap:
                        c = 1.0 / (cap - n[k]) + 1e-9 * np.random.random()
                        if c < bc:
                            bc, best = c, k
                if best >= 0 and bc < cb:
                    n[best] += 1
                    B -= 1
        if local_leak > 0:
            for k in range(K):
                bl[k] *= 1.0 - local_leak
        np.random.shuffle(order)
        for k in order:
            if n[k] == 0:
                continue
            hold = 1.0 / (cap - n[k] + 1)
            best, bc = -2, 1e300
            for m in range(12):
                j = nbr[k, m]
                if j == -1:
                    c = edge_cost + 1e-9 * np.random.random()
                    jj = -1
                elif n[j] < cap:
                    c = 1.0 / (cap - n[j]) + 1e-9 * np.random.random()
                    jj = j
                else:
                    continue
                if c < bc:
                    bc, best = c, jj
            cb = (
                box_cost
                * (box_cap / max(box_cap - B, 1) if box_cap > 0 else 1.0)
                * (1.0 + bl[k])
            )
            if cb < bc and cb < hold:
                n[k] -= 1
                B += 1
                if local_leak > 0:
                    bl[k] += 1.0
                if t >= rec_from:
                    out_emit[k] += 1
            elif bc < hold and best != -2:
                n[k] -= 1
                if best == -1:
                    if t >= rec_from:
                        out_edge[k] += 1
                else:
                    n[best] += 1
        if t >= rec_from:
            for k in range(K):
                hist[n[k]] += 1
    return out_emit, out_edge, hist, injected, B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--R", type=int, default=20)
    ap.add_argument("--cap", type=int, default=20)
    ap.add_argument("--drive", default="centre")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--ticks", type=int, default=40000)
    ap.add_argument("--box", type=float, default=0.25)
    ap.add_argument("--boxcap", type=int, default=0)
    ap.add_argument("--back", type=int, default=0)
    ap.add_argument("--edge", type=float, default=0.0)
    ap.add_argument("--leak", type=float, default=0.0)
    ap.add_argument("--closed", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    t0 = time.time()
    P, nbr = sheet(a.R)
    if a.closed:
        nbr = nbr.copy()
        edge_rows = np.where((nbr == -1).any(1))[0]
        r = np.hypot(P[:, 0], P[:, 1])
        for k in edge_rows:
            nbr[k][nbr[k] == -1] = k
    rr = np.hypot(P[:, 0], P[:, 1])
    K = len(P)
    if a.drive == "centre":
        drive_at = np.array([int(np.argmin(rr))])
    elif a.drive == "spot":
        drive_at = np.where(rr < 1.8)[0]
    elif a.drive.startswith("disk"):
        drive_at = np.where(rr < float(a.drive[4:]))[0]
    else:
        drive_at = np.random.default_rng(a.seed).choice(K, int(a.drive), replace=False)
    n = np.zeros(K, np.int64)
    rec_from = a.ticks // 2
    emit, edge, hist, inj, B = run(
        nbr,
        a.cap,
        n,
        drive_at,
        a.every,
        a.ticks,
        a.box,
        a.boxcap,
        a.back,
        a.seed,
        rec_from,
        a.edge,
        a.leak,
    )
    span = a.ticks - rec_from
    tot = emit.sum() + edge.sum()
    rb = np.arange(0, a.R + 1, max(1, a.R // 5))
    prof = [n[(rr >= rb[i]) & (rr < rb[i + 1])].mean() for i in range(len(rb) - 1)]
    emr = [
        emit[(rr >= rb[i]) & (rr < rb[i + 1])].sum() / max(emit.sum(), 1)
        for i in range(len(rb) - 1)
    ]
    hn = hist / hist.sum()
    print(
        f"clock sheet R {a.R} ({K} sites, 12 neighbours), cap {a.cap}, drive {a.drive} every {a.every}, box cost {a.box}"
        f"{f', local box occupancy leaks {a.leak}/tick' if a.leak else ''}{' (closed sheet)' if a.closed else f' (edge = cold body, cost {a.edge})'}{f', box cap {a.boxcap}, box returns {a.back}/tick' if a.boxcap else ''}"
        f" | out per tick {tot / span:.3f}: emitted {emit.sum() / max(tot, 1):.3f}, conducted to edge {edge.sum() / max(tot, 1):.3f} | box holds {B}"
        f" | {time.time() - t0:.1f}s"
    )
    print(
        "  fill by radius "
        + " ".join(f"{rb[i]}-{rb[i + 1]}:{prof[i]:.2f}" for i in range(len(prof)))
        + " | emission share by radius "
        + " ".join(f"{x:.2f}" for x in emr)
    )
    print(
        "  content histogram (fraction of sites with 0..cap quanta): "
        + " ".join(f"{x:.3f}" for x in hn[: min(len(hn), 21)])
    )


if __name__ == "__main__":
    main()
