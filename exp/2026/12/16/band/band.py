import argparse

import numpy as np


def theta(zeta):
    z = np.concatenate([zeta[-1:], zeta, zeta[:1]])
    return np.abs(z[2:] - z[:-2]) / 4


def tick(th, bloch=None, damp=None):
    N = len(th)
    U = np.zeros((2 * N, 2 * N), complex)
    c, s = np.cos(th), np.sin(th)
    for x in range(N):
        xl, xr = x - 1, x + 1
        ph_l = ph_r = 1.0
        if xl < 0:
            xl += N
            ph_l = bloch if bloch is not None else 0.0
        if xr >= N:
            xr -= N
            ph_r = np.conj(bloch) if bloch is not None else 0.0
        U[x, xl] += c[x] * ph_l
        U[x, N + xr] += 1j * s[x] * ph_r
        U[N + x, xl] += 1j * s[x] * ph_l
        U[N + x, N + xr] += c[x] * ph_r
    if damp is not None:
        U = np.concatenate([damp, damp])[:, None] * U
    return U


def profile(P, shrink):
    x = np.arange(P)
    return np.log(shrink) * np.sin(np.pi * x / P) ** 2


def bands(P, shrink, nk=64):
    zeta = profile(P, shrink)
    th = theta(zeta)
    out = []
    for kap in np.linspace(-np.pi, np.pi, nk, endpoint=False):
        U = tick(th, np.exp(1j * kap))
        w, V = np.linalg.eig(U)
        om = np.angle(w)
        N = P
        imb = (abs(V[:N]) ** 2).sum(0) - (abs(V[N:]) ** 2).sum(0)
        out.append((kap, om, imb))
    return out


def gap_near(out, P, target):
    allw = np.sort(np.concatenate([o[1] for o in out]))
    allw = allw[(allw > 0) & (allw < np.pi)]
    gaps = np.diff(allw)
    j = np.argmax(
        gaps * (np.abs((allw[:-1] + allw[1:]) / 2 - target) < 0.5 * np.pi / P)
    )
    return allw[j], allw[j + 1]


def cavity(P, shrink, Nl, D, lead=None):
    lead = lead or 4 * P
    zeta = np.concatenate(
        [
            np.zeros(lead),
            np.tile(profile(P, shrink), Nl),
            np.zeros(D),
            np.tile(profile(P, shrink), Nl),
            np.zeros(lead),
        ]
    )
    th = theta(zeta)
    n = len(th)
    x = np.arange(n)
    edge = np.minimum(x, n - 1 - x)
    damp = np.where(
        edge < lead // 2, np.exp(-(((lead // 2 - edge) / (lead / 2)) ** 2) * 0.5), 1.0
    )
    U = tick(th, None, damp)
    w = np.linalg.eigvals(U)
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shrink", type=float, default=0.25)
    a = ap.parse_args()
    print(
        f"1D layered gradient: zeta = ln({a.shrink}) sin^2(pi x / P), coupling theta = |grad zeta| / 2 per cell, L +1 / R -1 per tick; "
        f"the coupling |grad zeta| repeats every P/2, so the first gap sits near 2 pi / P; frequencies in units of pi / P (P cells per layer)"
    )
    for P in (8, 16, 32, 64):
        out = bands(P, a.shrink, 96)
        lo, hi = gap_near(out, P, 2 * np.pi / P)
        print(
            f"  P {P:3d}: first gap {lo * P / np.pi:.5f} - {hi * P / np.pi:.5f} (width {(hi - lo) * P / np.pi:.5f}, "
            f"centre {(hi + lo) / 2 * P / np.pi:.5f})",
            flush=True,
        )
    P = 16
    out = bands(P, a.shrink, 256)
    lo, hi = gap_near(out, P, 2 * np.pi / P)
    wc, half = (lo + hi) / 2, (hi - lo) / 2
    ks, ws, im = [], [], []
    for kap, om, imb in out:
        sel = (om > hi - 1e-12) & (om < hi + 0.6 * np.pi / P)
        if sel.any():
            j = np.argmin(np.where(sel, om, 9))
            ks.append(kap)
            ws.append(om[j])
            im.append(imb[j])
    ks, ws, im = map(np.array, (ks, ws, im))
    o = np.argsort(ks)
    ks, ws, im = ks[o], ws[o], im[o]
    k0 = ks[np.argmin(ws)]
    q = (ks - k0) / P
    vg = np.gradient(ws, ks) * P
    fit = np.polyfit(
        q[np.abs(q) < 0.3 * np.pi / P] ** 2,
        (ws[np.abs(q) < 0.3 * np.pi / P] - wc) ** 2,
        1,
    )
    ceff, D = np.sqrt(fit[0]), np.sqrt(fit[1])
    print(
        f"  upper band above the gap (P 16): fit (omega - centre)^2 = Delta^2 + c_eff^2 q^2: Delta {D * P / np.pi:.4f} (half-gap "
        f"{half * P / np.pi:.4f}), c_eff {ceff:.4f} cells/tick (bare walk 1)"
    )
    print(
        f"  max group velocity over the band {np.abs(vg).max():.4f} (< c_eff?), state imbalance (L - R share) vs group velocity:"
    )
    for f in (0.0, 0.25, 0.5, 0.75, 0.9):
        i = np.argmin(np.abs(np.abs(vg) - f * np.abs(vg).max()))
        e = ws[i] - wc
        print(
            f"    v/c_eff {abs(vg[i]) / ceff:.4f}: L-R imbalance {abs(im[i]):.4f} | Delta/(omega - centre) {D / e:.4f} vs "
            f"sqrt(1 - (v/c_eff)^2) {np.sqrt(max(0, 1 - (vg[i] / ceff) ** 2)):.4f}"
        )
    print(
        "  locking: cavity (uniform core of one layer length) between Nl layers each side, absorbing leads; slowest in-gap mode decay per tick:"
    )
    for P in (8, 16, 32):
        for Nl in (2, 4, 8, 12):
            outb = bands(P, a.shrink, 48)
            lo, hi = gap_near(outb, P, 2 * np.pi / P)
            best = None
            for D in range(P // 4, P + 1, max(1, P // 8)):
                w = cavity(P, a.shrink, Nl, D)
                om = np.angle(w)
                sel = (np.abs(om) > lo + 0.2 * (hi - lo)) & (
                    np.abs(om) < hi - 0.2 * (hi - lo)
                )
                if sel.any():
                    j = np.argmax(np.where(sel, abs(w), 0))
                    if best is None or abs(w[j]) > best[0]:
                        best = (abs(w[j]), abs(om[j]), D)
            if best:
                rate = -np.log(best[0])
                print(
                    f"    P {P:2d}, layers {Nl:2d}: core {best[2]} cells, mode at {best[1] * P / np.pi:.4f} (gap {lo * P / np.pi:.4f}-"
                    f"{hi * P / np.pi:.4f}), decay per tick {rate:.3e}, x P {rate * P:.3e}",
                    flush=True,
                )
            else:
                print(
                    f"    P {P:2d}, layers {Nl:2d}: no mode inside the gap", flush=True
                )


if __name__ == "__main__":
    main()
