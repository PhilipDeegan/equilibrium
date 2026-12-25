import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import erf

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "14/jeans"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "07/receiver"))
from bloch import HEX
from cube import geometry
from link3d import plaq_areas


def seed_A(bpos, lb, n, R, w, tor, pol):
    q = bpos - n / 2
    x, y, z = q[:, 0], q[:, 1], q[:, 2]
    rho = np.maximum(np.hypot(x, y), 1e-9)
    g = np.exp(-((rho - R) ** 2 + z**2) / w**2)
    Aphi = pol * rho * g
    G = (
        -tor
        * w
        * np.sqrt(np.pi)
        / 2
        * (erf((rho - R) / w) + erf(R / w))
        * np.exp(-(z**2) / w**2)
    )
    return (np.stack([-Aphi * y / rho, Aphi * x / rho, G], 1) * lb).sum(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--R", type=float, default=8.0)
    ap.add_argument("--w", type=float, default=2.5)
    ap.add_argument("--kind", default="linked")
    ap.add_argument("--Etot", type=float, default=1000.0)
    ap.add_argument("--dt", type=float, default=0.25)
    ap.add_argument("--t", type=float, default=200.0)
    ap.add_argument("--every", type=float, default=20.0)
    ap.add_argument("--live", type=int, default=1)
    ap.add_argument("--s", type=float, default=1.0)
    ap.add_argument("--m", type=float, default=1.0)
    ap.add_argument("--cb", type=float, default=0.3)
    ap.add_argument("--xi", type=float, default=3.0)
    ap.add_argument("--e0", type=float, default=1.0)
    ap.add_argument("--sB", type=float, default=0.0)
    ap.add_argument("--sJ", type=float, default=0.0)
    ap.add_argument("--wpmin", type=float, default=0.05)
    ap.add_argument("--uth", type=float, default=0.0)
    ap.add_argument("--dseed", type=float, default=0.0)
    a = ap.parse_args()
    n, dt = a.n, a.dt
    t0 = time.time()
    C, bpos, ev, od, ppos = geometry(n)
    CT = C.T.tocsr()
    H = np.array(HEX, float)
    lb = np.tile(H / 2, (n**3, 1))
    Ap = np.repeat(plaq_areas(), n**3, axis=0)
    N3 = n**3
    site_b = np.repeat(np.arange(N3), 8)
    site_p = np.tile(np.arange(N3), C.shape[0] // N3)
    cen = np.stack(np.unravel_index(np.arange(N3), (n, n, n)), 1) - n / 2 + 0.25

    def energy_B(A):
        B = C @ A
        return 0.5 * (B**2).sum()

    At = seed_A(bpos, lb, n, a.R, a.w, 1.0, 0.0)
    Apl = seed_A(bpos, lb, n, a.R, a.w, 0.0, 1.0)
    st, sp_ = np.sqrt(1 / energy_B(At)), np.sqrt(1 / energy_B(Apl))
    if a.kind == "linked":
        A = np.sqrt(a.Etot / 2) * (st * At + sp_ * Apl)
    elif a.kind == "mirror":
        A = np.sqrt(a.Etot / 2) * (st * At - sp_ * Apl)
    elif a.kind == "tor":
        A = np.sqrt(a.Etot) * st * At
    elif a.kind == "pol":
        A = np.sqrt(a.Etot) * sp_ * Apl
    B = C @ A
    D = np.zeros_like(A)
    if a.dseed > 0:
        D = CT @ B
        A_e = 0.5 * (B**2).sum()
        D *= np.sqrt(a.dseed * A_e / (0.5 * (D**2).sum()))
        f = np.sqrt(1 / (1 + a.dseed))
        D *= f
        B *= f
        A *= f
    Bp = B.copy()
    u = np.zeros(N3)
    pb = np.zeros(N3)
    kap = (a.cb / a.xi) ** 2

    def eps_of(v):
        return a.e0 + a.s * np.logaddexp(0, v)

    eps_s = eps_of(u)

    def mu_of(v):
        return 1.0 + a.sB * np.logaddexp(0, v)

    mu_s = mu_of(u)

    def wp_of(v):
        return a.wpmin + a.sJ * np.logaddexp(0, v - a.uth)

    wp_s = wp_of(u)
    J = np.zeros(8 * N3)

    def lap(v):
        g = v.reshape(n, n, n)
        return (
            sum(np.roll(g, sh, ax) for ax in range(3) for sh in (1, -1)) - 6 * g
        ).ravel()

    def Ku(v):
        return a.m * (kap * v - a.cb**2 * lap(v))

    def vec_b(f):
        return (
            np.stack(
                [
                    np.bincount(site_b, weights=f * lb[:, k], minlength=N3)
                    for k in range(3)
                ],
                1,
            )
            / 2
        )

    def vec_p(f):
        return (
            np.stack(
                [
                    np.bincount(site_p, weights=f * Ap[:, k], minlength=N3)
                    for k in range(3)
                ],
                1,
            )
            / 3
        )

    tube = (np.abs(np.hypot(cen[:, 0], cen[:, 1]) - a.R) < 2 * a.w) & (
        np.abs(cen[:, 2]) < 2 * a.w
    )
    resid = 0.0

    def report(t):
        eb = eps_s[site_b]
        ef = (
            0.5 * (D**2 / eb).sum()
            + 0.5 * (B * Bp / mu_s[site_p]).sum()
            + (0.5 * J**2 / wp_s[site_b]).sum()
        )
        band = (0.5 * pb**2 / a.m + 0.5 * u * Ku(u)).sum()
        dens = np.bincount(
            site_b, weights=0.5 * D**2 / eb, minlength=N3
        ) + np.bincount(site_p, weights=0.5 * B**2, minlength=N3)
        r2 = (dens * (cen**2).sum(1)).sum() / dens.sum()
        hel = (vec_b(A) * vec_p(B)).sum()
        return ef, band, dens[tube].sum() / dens.sum(), np.sqrt(r2), hel

    ef0, b0, f0, r0, h0 = report(0)
    print(
        f"live3d: carriers wp2 = {a.wpmin} + sJ {a.sJ} softplus(u - {a.uth}) (J kept when wp2 changes); sB {a.sB} (mu_p = 1 + sB softplus(u), B kept when mu changes), dseed {a.dseed}; Kelvin lattice {n}^3 periodic (no sponge); D on bonds, eps_b = e0 {a.e0} + s {a.s} softplus(u_site), B on plaquettes; band u per site "
        f"(m {a.m}, cb {a.cb}, xi {a.xi}), count-keeping: D fixed when eps changes, exact band exchange (discrete gradient); live {a.live}; seed {a.kind} "
        f"tube R {a.R} w {a.w}, E {a.Etot}; helicity/E {h0 / ef0:+.3f} | setup {time.time() - t0:.0f}s",
        flush=True,
    )
    E00 = ef0 + b0
    steps = int(round(a.t / dt))
    ev_ = int(round(a.every / dt))
    for s in range(1, steps + 1):
        J += dt * wp_s[site_b] * D / eps_s[site_b]
        D += dt * (CT @ (B / mu_s[site_p]) - J)
        if a.live:
            W = np.bincount(site_b, weights=D**2, minlength=N3)
            WB = np.bincount(site_p, weights=B**2, minlength=N3)
            WJ = np.bincount(site_b, weights=J**2, minlength=N3)
            Vf = (
                lambda v: 0.5 * W / eps_of(v)
                + 0.5 * WB / mu_of(v)
                + 0.5 * WJ / wp_of(v)
            )
            V0 = Vf(u)
            sg = 1 / (1 + np.exp(-u))
            sgJ = 1 / (1 + np.exp(-(u - a.uth)))
            dV0 = (
                -0.5 * W * a.s * sg / eps_s**2
                - 0.5 * WB * a.sB * sg / mu_s**2
                - 0.5 * WJ * a.sJ * sgJ / wp_s**2
            )
            un = u + dt * pb / a.m
            for it in range(80):
                dv = un - u
                small = np.abs(dv) < 1e-10
                dg = np.where(small, dV0, (Vf(un) - V0) / np.where(small, 1.0, dv))
                pn = pb - dt * (Ku(0.5 * (u + un)) + dg)
                nxt = u + 0.5 * dt * (pb + pn) / a.m
                err = np.abs(nxt - un).max()
                un = nxt
                if err < 1e-12:
                    break
            resid = max(resid, err)
            u, pb = un, pn
            eps_s = eps_of(u)
            mu_s = mu_of(u)
            wp_s = wp_of(u)
        Eb = D / eps_s[site_b]
        A -= dt * Eb
        Bp = B.copy()
        B -= dt * (C @ Eb)
        if s == 1:
            efa, ba, _, _, _ = report(dt)
            E00 = efa + ba
        if s % ev_ == 0:
            ef, band, fin, rr, hel = report(s * dt)
            print(
                f"  t {s * dt:7.1f}: in tube {fin:.4f} | rms r {rr:6.2f} | helicity/E0 {hel / E00:+.4f} | wp2 max {wp_s.max():6.2f} eps max {eps_s.max():6.2f} at r "
                f"{np.hypot(cen[np.argmax(eps_s), 0], cen[np.argmax(eps_s), 1]):5.1f} | field {ef / E00:.4f} band {band / E00:+.4f} | total-E0 {(ef + band - E00) / E00:+.2e} | "
                f"solver {resid:.0e} | {time.time() - t0:.0f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
