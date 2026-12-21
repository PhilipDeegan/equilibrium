import argparse
import time

import numpy as np
from live2d import mesh, tri_lattice


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--delta", type=float, default=0.05)
    ap.add_argument("--kap", type=float, default=1.0)
    ap.add_argument("--amp", type=float, default=0.1)
    ap.add_argument("--lam", type=float, default=8.0)
    ap.add_argument("--wid", type=float, default=12.0)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--transits", type=float, default=4.0)
    ap.add_argument("--live", type=int, default=1)
    ap.add_argument("--K", type=int, default=1)
    a = ap.parse_args()
    t0 = time.time()
    m = int(round(np.sqrt(a.n)))
    P, (Lx, Ly) = tri_lattice(m)
    s = np.sqrt(a.n / (Lx * Ly))
    P, Lx, Ly = P / s, Lx / s, Ly / s
    tv, toff, trie, tsg, ev, eoff = mesh(P, Lx, Ly)
    nf, ne = len(tv), len(ev)
    C = np.zeros((nf, ne))
    np.add.at(C, (np.repeat(np.arange(nf), 3), trie.ravel()), tsg.ravel())
    p = P[tv] + toff
    A0 = 0.5 * (
        (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
        - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1])
    )
    cots = np.zeros((nf, 3))
    for j in range(3):
        u = p[:, (j + 1) % 3] - p[:, j]
        v = p[:, (j + 2) % 3] - p[:, j]
        cots[:, j] = (u * v).sum(1) / (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    w = np.zeros(ne)
    for j in range(3):
        np.add.at(w, trie[:, (j + 1) % 3], 0.5 * cots[:, j])
    nlev = np.zeros(nf, np.int64)
    prog = np.zeros(nf, np.int64)
    done = 0
    store = np.zeros(nf)

    def area(nv):
        return A0 * (1 + a.delta * nv)

    def ulev(nv):
        return 0.5 * a.kap * A0 * (a.delta * nv) ** 2

    A = area(nlev)
    dv = P[ev[:, 1]] + eoff - P[ev[:, 0]]
    mid = P[ev[:, 0]] + 0.5 * dv
    pc = p.mean(1)
    k = 2 * np.pi / a.lam
    xc = Lx / 2
    g = np.exp(-((((mid[:, 0] - xc + Lx / 2) % Lx - Lx / 2) / a.wid) ** 2))
    D = a.amp * w * dv[:, 1] * g * np.cos(k * (mid[:, 0] - xc))
    gf = np.exp(-((((pc[:, 0] - xc + Lx / 2) % Lx - Lx / 2) / a.wid) ** 2))
    Phi = -a.amp * A * gf * np.cos(k * (pc[:, 0] - xc))
    D0 = D.copy()
    nbin = int(round(Lx))

    def energies():
        W = 0.5 * (D**2 / w).sum() + 0.5 * (Phi**2 / A).sum()
        return W, ulev(nlev).sum(), store.sum()

    def profile():
        h1 = np.histogram(
            mid[:, 0] % Lx, bins=nbin, range=(0, Lx), weights=0.5 * D**2 / w
        )[0]
        h2 = np.histogram(
            pc[:, 0] % Lx, bins=nbin, range=(0, Lx), weights=0.5 * Phi**2 / A
        )[0]
        return h1 + h2

    def width(pr):
        xs = np.arange(nbin) + 0.5
        c = np.angle((pr * np.exp(2j * np.pi * xs / nbin)).sum()) / (2 * np.pi) * nbin
        d = ((xs - c + nbin / 2) % nbin) - nbin / 2
        return np.sqrt((pr * d**2).sum() / pr.sum())

    W0, U0, S0 = energies()
    E0 = W0 + U0 + S0
    wid0 = width(profile())
    step_cost = (
        ulev(np.ones(1))[0] if np.isscalar(A0) else 0.5 * a.kap * A0.mean() * a.delta**2
    )
    fe_tri = (0.5 * Phi**2 / A)[gf > 0.5].mean()
    print(
        f"discrete2d: triangular lattice n {a.n}, {ne} edges, {nf} triangles; each triangle has an integer size level n (area A0 (1 + {a.delta} n)), "
        f"level cost kap/2 A0 (delta n)^2 (first step {step_cost:.3e}), per-triangle store pays / receives each step exactly (flux kept as a count); "
        f"a step progresses over K {a.K} ticks: a progress count advances one per tick while the bond pattern pushes that way (downhill, or back toward level 0 if the store covers it), falls back one per tick otherwise, and the level changes only when the count reaches K (settled exactly through the store); live {bool(a.live)}; wave lam {a.lam}, width {a.wid}, amp {a.amp}; "
        f"field energy {W0:.4e}, mean flux energy per triangle in the packet {fe_tri:.3e} ({fe_tri / step_cost:.2f} step costs) | {time.time() - t0:.0f}s",
        flush=True,
    )
    steps = int(round(a.transits * Lx / a.dt))
    ev_ = int(round(Lx / a.dt))
    nsteps = 0
    for it in range(1, steps + 1):
        Phi -= 0.5 * a.dt * (C @ (D / w))
        D += a.dt * (C.T @ (Phi / A))
        Phi -= 0.5 * a.dt * (C @ (D / w))
        if a.live:
            dEs = []
            for d in (1, -1):
                nn = nlev + d
                An = area(nn)
                dEs.append(
                    np.where(
                        An > 0,
                        0.5 * Phi**2 * (1 / np.where(An > 0, An, 1) - 1 / A)
                        + ulev(nn)
                        - ulev(nlev),
                        np.inf,
                    )
                )
            up, dn = dEs
            push = np.where((up < 0) & (up <= dn), 1, np.where(dn < 0, -1, 0))
            back = -np.sign(nlev)
            dEb = np.where(back > 0, up, np.where(back < 0, dn, np.inf))
            push = np.where((push == 0) & (back != 0) & (store >= dEb), back, push)
            same = (push != 0) & ((np.sign(prog) == push) | (prog == 0))
            prog = np.where(same, prog + push, prog - np.sign(prog))
            fire = np.abs(prog) >= a.K
            d = np.sign(prog)
            dEf = np.where(d > 0, up, dn)
            fire &= store >= dEf
            store = np.where(fire, store - dEf, store)
            nlev = np.where(fire, nlev + d, nlev)
            prog = np.where(fire, 0, prog)
            A = area(nlev)
            nsteps += int(fire.sum())
        if it % ev_ == 0:
            W, U, S = energies()
            pr = profile()
            ov = (D * D0 / w).sum() / (D0 * D0 / w).sum()
            print(
                f"  transit {it // ev_}: width {width(pr) / wid0:.4f} | field {W / E0:.6f} levels {U / E0:.2e} stores {S / E0:.2e} | total-1 {(W + U + S) / E0 - 1:+.1e} | "
                f"overlap {ov:+.4f} | completed steps {nsteps}, in progress {(prog != 0).sum()}, triangles off level 0 {(nlev != 0).sum()}, level range [{nlev.min()}, {nlev.max()}] | {time.time() - t0:.0f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
