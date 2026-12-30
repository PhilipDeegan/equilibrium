"""C++ walk version of spring.py (AdaptiveLattice::step_walk; same seed, scores, plots), plus --z0 (start height) and
--sponge. Spring coil (Philip 10-02: a coil is a spring, each turn advances toroidally -- the 10-02 meridional loops were
stellarator-like, no horizontal element): one continuous vortex strand along the torus helix
    theta_tor = s, theta_pol = N s + 2 pi j / S,  s in [0, 2 pi)
(N poloidal turns per toroidal circuit, S parallel strands = multi-start), minor radius a, centre circle r0.
Same rule as coil.py / gp.py (real-form Dirac walk + local density turn, uniform background, sponge to background).

Seed: phase = q Omega / 2, Omega = solid angle the closed strand(s) subtend (Van Oosterom-Strackee, cone to a
generic apex; Omega is defined mod 4 pi, the phase mod 2 pi), so the winding around the strand is q everywhere along it;
envelope d / sqrt(d^2 + xi^2), d = distance to the nearest strand.
Scores (co-moving: torus centre (rc, zc) = core-weighted mean (rho, z)): core cells (rho < 0.25 rho0); phase winding
along the centre circle (= N S while every turn is intact) and along a meridional circle of radius a + 3 xi around the
tube (= S, the toroidal circuit); mean minor radius of the core; helix phase arg sum w exp(i (theta_pol - N
theta_tor)) (spring advance / rotation). Full state (L, R) at plot times in /bk/dst/2026/10/02/coil/<name>/.
"""

import argparse
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from equilibrium.substrate.walk import (
    CppWalk,
    cpp_sphere,
    healing_g,
    solid_angle,
    sponge_factor,
)

here = Path(__file__).parent
p = argparse.ArgumentParser()
p.add_argument("--m", type=float, default=0.5)
p.add_argument("--xi", type=float, default=3.9)
p.add_argument("--rho0", type=float, default=1.0)
p.add_argument(
    "--p", type=int, default=7, help="poloidal turns in total (torus knot (p, Qt))"
)
p.add_argument(
    "--Qt", type=int, default=2, help="toroidal circuits before the strand closes"
)
p.add_argument("--S", type=int, default=1, help="parallel strands")
p.add_argument("--q", type=int, default=1)
p.add_argument("--a", type=float, default=10.0)
p.add_argument("--r0", type=float, default=30.0)
p.add_argument("--R", type=float, default=72.0)
p.add_argument("--T", type=int, default=1200)
p.add_argument("--every", type=int, default=20)
p.add_argument("--n_plot", type=int, default=4)
p.add_argument("--damp", type=float, default=0.05)
p.add_argument("--seg_per_turn", type=int, default=96)
p.add_argument("--z0", type=float, default=0.0)
p.add_argument(
    "--theta0",
    type=float,
    default=0.0,
    help="rotate the seed strand about z by this many degrees",
)
p.add_argument(
    "--walk_xi",
    action="store_true",
    help="xi = true core width (walk dispersion n/(6m)), not the c^2 = 1/3 label",
)
p.add_argument("--sponge", type=float, default=0.25)
p.add_argument("--threads", type=int, default=8)
p.add_argument(
    "--recentre",
    type=int,
    default=0,
    help="every this many ticks shift the state by whole lattice vectors along z so zc ~ 0 (0 = off)",
)
p.add_argument(
    "--parity",
    action="store_true",
    help="alternate with the parity-image tick (walk.py parity; aniso/status.md)",
)
p.add_argument(
    "--axis",
    default="z",
    choices=["z", "111"],
    help="torus axis along the lattice z (4-fold) or [111] (3-fold)",
)
p.add_argument("--tag", default="")
p.add_argument(
    "--resume",
    default="",
    help="state_t*.npz to continue from (its t, z_shift); seed skipped",
)
p.add_argument("--snap_root", default=str(Path(__file__).resolve().parent / "state"))
p.add_argument(
    "--probe_every",
    type=int,
    default=40,
    help="in-run coil / axis-ring probes every this many ticks (0 = off)",
)
args = p.parse_args()
c2 = 1.0 / 3.0
xi = args.xi
g = healing_g(args.m, xi, args.rho0, walk=args.walk_xi)
assert (
    np.gcd(args.p, args.Qt) == 1
), "p, Qt must be coprime (one closed strand); use --S for parallel strands"
IOTA = args.p / args.Qt
name = f"knot_p{args.p}_Q{args.Qt}_S{args.S}_q{args.q}_a{args.a:g}_r{args.r0:g}_xi{xi:g}_m{args.m:g}_R{args.R:g}_z{args.z0:g}{'_wxi' if args.walk_xi else ''}{'_rc' if args.recentre else ''}{f'_th{args.theta0:g}' if args.theta0 else ''}{'_par' if args.parity else ''}{'' if args.axis == 'z' else '_ax' + args.axis}{args.tag}"

run_dir = here / Path(*name.split("_"))
run_dir.mkdir(parents=True, exist_ok=True)
t0 = time.time()
alat = cpp_sphere(args.R, n_threads=args.threads)
pos = np.array(alat[0].leaf_pos)  # lattice frame
A_C = 2 / np.sqrt(3)  # conventional cube edge = lattice vector along z (hex distance 1)
if args.axis == "z":
    ROT, STEP = np.eye(3), A_C
else:  # torus frame (e1, e2, n) in lattice coordinates; recentre by the body vector (A_C / 2)(1, 1, 1), length 1
    n_ = np.ones(3) / np.sqrt(3)
    e1 = np.array([1.0, -1.0, 0.0]) / np.sqrt(2)
    ROT, STEP = np.stack([e1, np.cross(n_, e1), n_], 1), 1.0
posT = (
    pos @ ROT
)  # torus frame: every diagnostic works here; the walk stays on the lattice
x, y, z = posT.T
rho_c = np.hypot(x, y)
th_c = np.arctan2(y, x)
r_all = np.linalg.norm(pos, axis=1)
a0 = np.sqrt(args.rho0)


def strand(j):
    s = np.linspace(0, 2 * np.pi * args.Qt, args.p * args.seg_per_turn, endpoint=False)
    tp = IOTA * s + 2 * np.pi * j / args.S
    rr = args.r0 + args.a * np.cos(tp)
    s0 = s + np.radians(args.theta0)
    return np.stack(
        [rr * np.cos(s0), rr * np.sin(s0), args.z0 + args.a * np.sin(tp)], 1
    )


strands = [strand(j) for j in range(args.S)]  # torus frame
strandsL = [P @ ROT.T for P in strands]  # lattice frame
f_sp, r_inner = sponge_factor(pos, sponge=args.sponge, damp=args.damp)
w = CppWalk(alat, 0, m=args.m, g=g, rho0=args.rho0, f=f_sp, parity=args.parity)
t_start, z_shift = 0, 0.0  # total lattice shift applied (true z = z + z_shift)
if args.resume:
    ck = np.load(args.resume)
    t_start, z_shift = int(ck["t"]), float(ck["z_shift"])
    w.set_state(ck["L"], ck["R"], t=t_start)
    del ck
else:
    Om = sum(solid_angle(P, pos, n_threads=args.threads) for P in strandsL)
    d = cKDTree(np.concatenate(strandsL)).query(pos)[0]
    w.seed(a0 * d / np.sqrt(d**2 + xi**2) * np.exp(1j * args.q * Om / 2))
    del Om, d
inner = r_all < r_inner
assert max(np.linalg.norm(P, axis=1).max() for P in strands) + 3 * xi < r_inner
tree = cKDTree(posT)
ps = np.linspace(0, 2 * np.pi, 256, endpoint=False)
rm = args.a + 3 * xi


def probes(rc, zc):
    """centre circle and meridional circle (y = 0, x > 0) of the torus centred at (rho, z) = (rc, zc)."""
    pc = tree.query(np.stack([rc * np.cos(ps), rc * np.sin(ps), zc + 0 * ps], 1))[1]
    pm = tree.query(np.stack([rc + rm * np.cos(ps), 0 * ps, zc + rm * np.sin(ps)], 1))[
        1
    ]
    return pc, pm


snap_dir = Path(args.snap_root) / name
snap_dir.mkdir(parents=True, exist_ok=True)
np.save(snap_dir / "pos.npy", posT)


print(
    f"{name}: N_cells={len(pos)} build+seed {time.time() - t0:.0f}s; g {g:.4f} xi {xi:.2f}; strand pitch "
    f"iota {IOTA:.3f}, perpendicular strand spacing "
    f"{2 * np.pi * args.r0 * args.a / (args.S * np.hypot(args.Qt * args.r0, args.p * args.a)):.1f} cells; expect centre-circle "
    f"winding {args.p * args.S}, meridional {args.Qt * args.S}",
    flush=True,
)


def amp():
    return w.amp()


def winding(a_, idx):
    return np.sum(np.angle(a_[idx][np.r_[1 : len(idx), 0]] / a_[idx])) / (2 * np.pi)


def recentre(zc):
    """shift the state down by n whole lattice vectors along z (n = round(zc / A_C)): cell j takes the state of the
    cell at pos_j + n A_C z^; cells with no such source take the background. Exact on the lattice.
    """
    global z_shift
    nz = int(round(zc / STEP))
    if nz == 0:
        return 0
    dist, src = tree.query(posT + np.array([0, 0, nz * STEP]))
    ok = dist < 1e-6
    L, R = w.state()
    gL, gR = w.bg(w.t)
    L2 = np.where(ok[:, None], L[src], gL[None, :])
    R2 = np.where(ok[:, None], R[src], gR[None, :])
    w.set_state(L2, R2)
    z_shift += nz * STEP
    return nz


def state(rho_, a_):
    """co-moving: the torus centre (rc, zc) = core-weighted mean (rho, z) of the coil-only core (rho_cyl > r0 / 2, so an
    axis ring does not bias it); probes and minor radius relative to it. Also the deficit sum(rho0 - rho) within a + 4 xi
    (D_near) and a + 1.5 xi (D_core) of the centre circle."""
    core = (rho_ < 0.25 * args.rho0) & inner & (rho_c > 0.5 * args.r0)
    n = core.sum()
    if not n:
        return [n] + [np.nan] * 8 + [z_shift]
    wt = (args.rho0 - rho_)[core]
    rc, zc = np.sum(wt * rho_c[core]) / wt.sum(), np.sum(wt * z[core]) / wt.sum()
    pc, pm = probes(rc, zc)
    wc, wm = winding(a_, pc), winding(a_, pm)
    dm = np.hypot(rho_c[core] - rc, z[core] - zc)
    thp = np.arctan2(z[core] - zc, rho_c[core] - rc)
    hel = np.angle(np.sum(wt * np.exp(1j * (thp - IOTA * th_c[core]))))
    dt_ = np.hypot(rho_c - rc, z - zc)
    Dn = np.sum((args.rho0 - rho_)[(dt_ < args.a + 4 * xi) & inner])
    Dc = np.sum((args.rho0 - rho_)[(dt_ < args.a + 1.5 * xi) & inner])
    return [n, np.sum(wt * dm) / wt.sum(), hel, wc, wm, rc, zc, Dn, Dc, z_shift]


OFFS = [(0.0, 0.0)] + [
    (r * np.cos(t), r * np.sin(t))
    for r in (2.0, 4.0)
    for t in np.arange(7) * 2 * np.pi / 7
]
KS = sorted({2, 3, 4, 6, 8, args.p})


def probe(rho_, a_):
    """coil-only (rho_cyl > r0 / 2) and axis-ring (rho_cyl < r0 / 2) pieces of the core. Coil: centre (rc, zc),
    centre-circle windings over 15 offset circles + min rho on them, tube cross-section aspect (meridional second
    moments: sqrt(l_max / l_min), long-axis angle from the rho direction), k-harmonics of the z-undulation and the
    radial deviation (amp, phase deg). Axis ring: cells, radius, z, winding on a meridional circle of radius 4 about
    its core."""
    core = (rho_ < 0.25 * args.rho0) & inner
    cc = core & (rho_c > 0.5 * args.r0)
    ca = core & (rho_c <= 0.5 * args.r0)
    out = {
        "t": w.t,
        "z_shift": z_shift,
        "n_coil": int(cc.sum()),
        "n_axis": int(ca.sum()),
    }
    if cc.sum():
        wt = (args.rho0 - rho_)[cc]
        rc, zc = np.sum(wt * rho_c[cc]) / wt.sum(), np.sum(wt * z[cc]) / wt.sum()
        wn, mr = [], np.inf
        for dr, dz in OFFS:
            idx = tree.query(
                np.stack(
                    [(rc + dr) * np.cos(ps), (rc + dr) * np.sin(ps), zc + dz + 0 * ps],
                    1,
                )
            )[1]
            wn.append(int(round(winding(a_, idx))))
            mr = min(mr, rho_[idx].min())
        dR, dZ = rho_c[cc] - rc, z[cc] - zc
        C = np.cov(np.stack([dR, dZ]), aweights=wt)
        ev, evec = np.linalg.eigh(C)
        out.update(
            rc=rc,
            zc=zc,
            wind=np.array(wn),
            wind_min_rho=mr,
            aspect=np.sqrt(ev[1] / max(ev[0], 1e-12)),
            tilt=np.degrees(np.arctan2(evec[1, 1], evec[0, 1])) % 180,
            rad=np.sqrt(np.trace(C)),
        )
        th = th_c[cc]
        for k in KS:
            e = np.exp(-1j * k * th)
            fz, fr = (
                2 * np.sum(wt * dZ * e) / wt.sum(),
                2 * np.sum(wt * dR * e) / wt.sum(),
            )
            out[f"z{k}"], out[f"r{k}"] = fz, fr
        off = np.nonzero(
            (rho_ < 0.6) & inner & (np.hypot(rho_c - rc, z - zc) >= args.a + 4 * xi)
        )[0]
        pcs = []
        if len(off):
            po = cKDTree(pos[off]).query_pairs(1.0 + 1e-6, output_type="ndarray")
            nc, lab = connected_components(
                coo_matrix(
                    (np.ones(len(po)), (po[:, 0], po[:, 1])), shape=(len(off), len(off))
                ),
                directed=False,
            )
            for c in range(nc):
                idx = off[lab == c]
                if len(idx) >= 10:
                    pcs.append(
                        (
                            len(idx),
                            rho_[idx].min(),
                            np.sum(args.rho0 - rho_[idx]),
                            rho_c[idx].mean(),
                            np.degrees(np.arctan2(y[idx].mean(), x[idx].mean())),
                            z[idx].mean() - zc,
                        )
                    )
        out["pieces"] = np.array(sorted(pcs, key=lambda c_: -c_[2]))
    if ca.sum() >= 20:
        wt = (args.rho0 - rho_)[ca]
        ra = np.sum(wt * rho_c[ca]) / wt.sum()
        za = np.sum(wt * z[ca]) / wt.sum()
        idx = tree.query(
            np.stack([ra + 4 * np.cos(ps), 0 * ps, za + 4 * np.sin(ps)], 1)
        )[1]
        out.update(ra=ra, za=za, wind_axis=winding(a_, idx))
    return out


def probe_line(o):
    s_ = f"P t {o['t']}: coil {o['n_coil']}"
    if "rc" in o:
        u = np.unique(o["wind"])
        s_ += (
            f" c ({o['rc']:.1f},{o['zc']:+.1f}) wind {'/'.join(str(v) for v in u)} minrho {o['wind_min_rho']:.2f}"
            f" asp {o['aspect']:.2f} tilt {o['tilt']:.0f} rad {o['rad']:.2f} |"
            + "".join(
                f" k{k} z {abs(o[f'z{k}']):.2f}@{np.degrees(np.angle(o[f'z{k}'])) / k:+.1f}"
                f" r {abs(o[f'r{k}']):.2f}@{np.degrees(np.angle(o[f'r{k}'])) / k:+.1f}"
                for k in KS
            )
        )
    s_ += f" | axis {o['n_axis']}"
    pc_ = o.get("pieces", np.zeros((0, 6)))
    if len(pc_):
        s_ += f" | pieces {len(pc_)} D {pc_[:, 2].sum():.0f}: " + " ".join(
            f"[{int(c_[0])} {c_[1]:.2f} r{c_[3]:.0f} th{c_[4]:+.0f} z{c_[5]:+.0f}]"
            for c_ in pc_[:4]
        )
    if "ra" in o:
        s_ += f" r {o['ra']:.1f} z {o['za']:+.1f} wind {o['wind_axis']:+.2f}"
    return s_


def plot(tag, rc=None, zc=0.0):
    rc = args.r0 if rc is None or not np.isfinite(rc) else rc
    zc = 0.0 if not np.isfinite(zc) else zc
    from scipy.interpolate import griddata

    rho_ = w.density()
    lim = args.R
    gg = np.linspace(-lim, lim, 401)
    G1, G2 = np.meshgrid(gg, gg)
    fig, ax = plt.subplots(1, 3, figsize=(19, 6))
    zp = z[np.argmin(np.abs(z - zc))]
    m_ = (
        (np.abs(z - zp) < (0.05 if args.axis == "z" else 0.5))
        & (np.abs(x) < lim + 2)
        & (np.abs(y) < lim + 2)
    )
    im = ax[0].imshow(
        griddata((x[m_], y[m_]), rho_[m_], (G1, G2), method="linear"),
        origin="lower",
        extent=(-lim, lim, -lim, lim),
        cmap="viridis",
    )
    ax[0].set_title(f"density, xy lattice plane z = {zp:+.2f} (nearest zc)")
    fig.colorbar(im, ax=ax[0], shrink=0.8)
    core = (rho_ < 0.25 * args.rho0) & inner
    sc = ax[1].scatter(
        x[core],
        y[core],
        c=z[core] - zc,
        s=1,
        cmap="coolwarm",
        vmin=-args.a - xi,
        vmax=args.a + xi,
    )
    for P in strands:
        ax[1].plot(*P[:, :2].T, "k-", lw=0.3, alpha=0.4)
    ax[1].add_patch(plt.Circle((0, 0), r_inner, fill=False, ls="--", color="k", lw=0.6))
    ax[1].set_xlim(-lim, lim)
    ax[1].set_ylim(-lim, lim)
    ax[1].set_aspect("equal")
    ax[1].set_title(
        f"core cells (rho < 0.25), colour z - zc (zc {zc:+.1f}); grey = seed strand"
    )
    fig.colorbar(sc, ax=ax[1], shrink=0.8)
    lim2 = args.a + 4 * xi
    m2 = (
        (np.abs(y) < (0.3 if args.axis == "z" else 0.6))
        & (x > 0)
        & (np.abs(x - rc) < lim2 + 2)
        & (np.abs(z - zc) < lim2 + 2)
    )
    g2 = np.linspace(-lim2, lim2, 201)
    H1, H2 = np.meshgrid(rc + g2, zc + g2)
    im = ax[2].imshow(
        griddata((x[m2], z[m2]), rho_[m2], (H1, H2), method="linear"),
        origin="lower",
        extent=(rc - lim2, rc + lim2, zc - lim2, zc + lim2),
        cmap="viridis",
    )
    ax[2].set_title("density, meridional plane y = 0, centred on (rc, zc)")
    fig.colorbar(im, ax=ax[2], shrink=0.8)
    fig.suptitle(f"{name}  t = {w.t}  (frame shifted by {z_shift:+.1f} in z)")
    fig.tight_layout()
    fig.savefig(run_dir / f"{tag}.png", dpi=80)
    plt.close(fig)


plot(f"t{t_start:05d}" if t_start else "t0000")
rec, prb = [], []
probe_path = run_dir / f"probes_from{t_start}.npz"
t0 = time.time()
plot_every = max(args.every, (args.T // args.n_plot) // args.every * args.every)
for t in range(t_start, args.T + 1, args.every):
    if True:
        rho_, a_ = w.density(), amp()
        st = state(rho_, a_)
        rec.append([t] + st)
        if args.probe_every and t % args.probe_every < args.every:
            prb.append(probe(rho_, a_))
            el = time.time() - t0
            eta = (args.T - t) * el / max(t - t_start, 1)
            print(
                probe_line(prb[-1]) + f" | wall {el:.0f}s ETA {eta / 60:.0f} min",
                flush=True,
            )
        del rho_, a_
        if t % (plot_every // 2) < args.every:
            print(
                f"  t {t}: core cells {st[0]}, minor radius {st[1]:.1f}, helix phase {st[2]:+.3f}, winding centre "
                f"circle {st[3]:+.2f}, meridional {st[4]:+.2f}, centre (rho, z) ({st[5]:.1f}, {st[6]:+.1f}), "
                f"D_near {st[7]:.0f} D_core {st[8]:.0f}, frame shift {st[9]:+.1f}",
                flush=True,
            )
        if t % plot_every < args.every and (t > t_start or not args.resume):
            Ls, Rs = w.state()
            np.savez(snap_dir / f"state_t{t:05d}.npz", t=t, L=Ls, R=Rs, z_shift=z_shift)
        if t and t % plot_every < args.every:
            plot(f"t{t:05d}", st[5], st[6])
            if prb:
                np.savez(probe_path, probes=np.array(prb, dtype=object))
    if (
        args.recentre
        and t > t_start
        and t % args.recentre < args.every
        and np.isfinite(st[6])
    ):
        recentre(st[6])
    if t < args.T:
        w.step(args.every)
rec = np.array(rec, float)
print(f"  {args.T} ticks in {time.time() - t0:.0f}s", flush=True)
if prb:
    np.savez(probe_path, probes=np.array(prb, dtype=object))
np.savez(
    run_dir / (f"rec_from{t_start}.npz" if t_start else "rec.npz"),
    rec=rec,
    args=str(vars(args)),
    xi=xi,
    g=g,
)
