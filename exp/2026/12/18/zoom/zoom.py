import argparse
import hashlib

import numpy as np
from scipy.interpolate import CubicSpline


def lag(tp, fp, t):
    m = min(4, len(tp))
    i = int(np.clip(np.searchsorted(tp, t) - m // 2, 0, len(tp) - m))
    ts, fs = tp[i : i + m], fp[i : i + m]
    out = 0.0
    for a in range(m):
        w = 1.0
        for b in range(m):
            if b != a:
                w *= (t - ts[b]) / (ts[a] - ts[b])
        out = out + w * fs[a]
    return out


class Level:
    pass


def level0(n0, nu, phase, pad):
    h = 1.0 / n0
    dt = nu * h
    k = 2 * np.pi
    w = 2 / dt * np.arcsin(nu * np.sin(k * h / 2))
    xs = 4.5 * h
    xn = np.arange(n0) * h
    xb = xn + h / 2
    L = Level()
    L.h, L.dt, L.x0 = h, dt, 0.0
    L.tE = np.arange(-pad, pad + 2) * dt
    L.tB = (np.arange(-pad, pad + 1) + 0.5) * dt
    f = (lambda th: np.cos(th)) if phase == "crest" else (lambda th: np.sin(th))
    L.E = np.array([f(k * (xn - xs) - w * t) for t in L.tE])
    L.B = np.array([-f(k * (xb - xs) - w * t) for t in L.tB])
    L.xn, L.xb, L.periodic, L.xs, L.w, L.k, L.f = xn, xb, True, xs, w, k, f
    return L


def sample(P, arr, xp, tp, x, t):
    vals = np.array([lag(tp, arr[:, j], t) for j in range(arr.shape[1])])
    if P.periodic:
        per = 1.0
        xx = np.concatenate([xp - per, xp, xp + per])
        vv = np.concatenate([vals, vals, vals])
        return CubicSpline(xx, vv)(x)
    return CubicSpline(xp, vals)(x)


def child(P, ncell):
    C = Level()
    C.h, C.dt, C.periodic = P.h / 3, P.dt / 3, False
    xs = P.xs
    C.xn = xs + (np.arange(ncell + 1) - ncell / 2) * C.h
    C.xb = C.xn[:-1] + C.h / 2
    C.xs = xs
    nt = int(round(P.dt * 3**0 / C.dt)) if False else None
    return C


def run_child(P, ncell, nsteps, cache):
    C = child(P, ncell)
    lam = C.dt / C.h
    E = np.zeros((nsteps + 1, ncell + 1))
    B = np.zeros((nsteps, ncell))
    E[0] = sample(P, P.E, P.xn, P.tE, C.xn, 0.0)
    B0 = sample(P, P.B, P.xb, P.tB, C.xb, C.dt / 2)
    b = B0.copy()
    bl = lambda t: sample(P, P.E, P.xn, P.tE, C.xn[[0, -1]], t)
    for n in range(nsteps):
        B[n] = b
        e = E[n].copy()
        e[1:-1] += lam * (b[1:] - b[:-1])
        e[[0, -1]] = bl((n + 1) * C.dt)
        E[n + 1] = e
        b = b + lam * (e[1:] - e[:-1])
    C.E, C.B = E, B
    C.tE = np.arange(nsteps + 1) * C.dt
    C.tB = (np.arange(nsteps) + 0.5) * C.dt
    return C


def ctx_uniform(seed, n, j):
    hsh = hashlib.blake2b(f"{seed}:{n}:{j}".encode(), digest_size=8).digest()
    return int.from_bytes(hsh, "little") / 2**64


def counts(C, P, A, rule, seed):
    q = 1.0 / A
    lam = C.dt / C.h
    nsteps = len(C.B)
    nE = np.round(C.E[0] / q).astype(np.int64)
    nB = np.round(C.B[0] / q).astype(np.int64)
    rE = np.zeros(len(nE))
    rB = np.zeros(len(nB))
    hist = [nE.copy()]
    sw = 0
    for n in range(nsteps):
        inc = lam * (nB[1:] - nB[:-1]).astype(float)
        if rule == "round":
            d = np.round(inc).astype(np.int64)
        elif rule == "carry":
            rE[1:-1] += inc
            d = np.round(rE[1:-1]).astype(np.int64)
            rE[1:-1] -= d
        else:
            fl = np.floor(inc)
            u = np.array([ctx_uniform(seed, n, j) for j in range(len(inc))])
            d = (fl + (u < inc - fl)).astype(np.int64)
        new = nE.copy()
        new[1:-1] += d
        new[[0, -1]] = np.round(C.E[n + 1, [0, -1]] / q).astype(np.int64)
        sw += int((new[1:-1] != nE[1:-1]).sum())
        nE = new
        incb = lam * (nE[1:] - nE[:-1]).astype(float)
        if rule == "round":
            db = np.round(incb).astype(np.int64)
        elif rule == "carry":
            rB += incb
            db = np.round(rB).astype(np.int64)
            rB -= db
        else:
            fl = np.floor(incb)
            u = np.array([ctx_uniform(seed + 7919, n, j) for j in range(len(incb))])
            db = (fl + (u < incb - fl)).astype(np.int64)
        nB = nB + db
        hist.append(nE.copy())
    H = np.array(hist) * q
    err = H - C.E
    out = {
        "rms": np.sqrt((err[:, 1:-1] ** 2).mean()),
        "switch": sw / (nsteps * (len(nE) - 2)),
    }
    for blk in (3, 9):
        m = (len(nE) - 1) // blk
        hb = np.array([H[:, i * blk : i * blk + blk].mean(1) for i in range(m)]).T
        cb = np.array([C.E[:, i * blk : i * blk + blk].mean(1) for i in range(m)]).T
        out[f"blk{blk}"] = np.sqrt(((hb - cb) ** 2).mean())
    ch = np.abs(np.diff(C.E[:, 1:-1], axis=0)).mean()
    out["cont_change_counts"] = ch / q
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n0", type=int, default=24)
    ap.add_argument("--nu", type=float, default=0.5)
    ap.add_argument("--levels", type=int, default=6)
    ap.add_argument("--phase", default="crest")
    ap.add_argument("--ncell", type=int, default=27)
    a = ap.parse_args()
    L0 = level0(a.n0, a.nu, a.phase, 3)
    print(
        f"zoom: coarse rule = Yee leapfrog (E_t = B_x, B_t = E_x), one wavelength in {a.n0} cells, periodic, {a.nu} cell per tick; "
        f"discrete eigenmode (repeats exactly); zoom point = {a.phase} at the coarse step's start; each level: centre 9 parent cells "
        f"-> {a.ncell} cells, tick / 3, driven at its two ends by the parent (cubic in space, 4-point in parent ticks), covering "
        f"the same single coarse tick",
        flush=True,
    )
    levels = [L0]
    P = L0
    for k in range(1, a.levels + 1):
        C = run_child(P, a.ncell, 3**k, None)
        if P.periodic:
            ip = [int(round((x - 0) / P.h)) % len(P.xn) for x in C.xn[::3]]
            pe = np.array(
                [P.E[np.argmin(np.abs(P.tE - m * P.dt)), ip] for m in range(2)]
            )
            ce = C.E[[0, 3]][:, ::3]
        else:
            pe = P.E[:, 9:19]
            ce = C.E[::3][:, ::3]
        cons = np.abs(ce - pe).max()
        ex = (
            np.array([L0.f(L0.k * (C.xn - L0.xs) - L0.w * t) for t in C.tE])
            if True
            else None
        )
        dex = np.abs(C.E - ex).max()
        xr = C.xn - L0.xs
        c2 = np.polyfit(xr, C.E[0], 2)
        res = C.E[0] - np.polyval(c2, xr)
        width = xr[-1] - xr[0]
        lin = np.polyfit(xr, C.E[0], 1)
        nl = np.abs(C.E[0] - np.polyval(lin, xr)).max()
        chg = np.abs(np.diff(C.E, axis=0)).mean()
        print(
            f"level {k}: cell {C.h:.3e} wavelengths, tick {C.dt:.3e}, {3**k} ticks, region {width:.3e} wavelengths; "
            f"field at start: mean {C.E[0].mean():+.6f}, across-region change {lin[0] * width:+.3e}, departure from straight {nl:.2e}, "
            f"quadratic residual {np.abs(res).max():.1e}; mean change per tick {chg:.2e}; consistency with parent (shared nodes/ticks) "
            f"{cons:.1e}; vs coarse rule's own eigenmode evaluated there {dex:.1e}",
            flush=True,
        )
        levels.append(C)
        P = C
    C, P = levels[-1], levels[-2]
    print(
        f"count realisation at level {a.levels} ({a.ncell} cells x {3 ** a.levels} ticks, driven ends rounded to counts):",
        flush=True,
    )
    for A in (1e2, 1e3, 1e4, 1e5, 1e6):
        for rule in ("round", "carry", "context"):
            seeds = (0,) if rule != "context" else (0, 1, 2)
            rs = [counts(C, P, A, rule, s) for s in seeds]
            m = {key: np.mean([r[key] for r in rs]) for key in rs[0]}
            print(
                f"  amplitude {A:.0e} counts, rule {rule:7s}: continuum change {m['cont_change_counts']:.3f} counts/cell/tick | "
                f"cells switching per tick {m['switch']:.4f} | error rms per cell {m['rms'] * A:.3f} counts, 3-block {m['blk3'] * A:.3f}, "
                f"9-block {m['blk9'] * A:.3f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
