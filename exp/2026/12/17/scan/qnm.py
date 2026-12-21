import argparse

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from wkb import family


def resonances(n, ell, R0, Rmax, dr=0.1, sigma=0.6, target=0.1, k=12, vec=False):
    r = np.arange(dr, Rmax, dr)
    s = np.where(r > R0, sigma * ((r - R0) / (Rmax - R0)) ** 2 * 3, 0.0)
    gs = 1 + 1j * s
    rs = r + 1j * np.concatenate([[0], np.cumsum(0.5 * (s[1:] + s[:-1]) * dr)])
    nv = n(r)
    nv = np.where(r > R0, 1.0, nv)
    lnn = np.log(nv)
    N = len(r)
    gh = 1 + 1j * np.interp(r + dr / 2, r, s)
    nh = np.exp(np.interp(r + dr / 2, r, lnn))
    rh = np.interp(r + dr / 2, r, rs.real) + 1j * np.interp(r + dr / 2, r, rs.imag)
    w = rh / (nh * gh)
    main = -(w + np.concatenate([[rs[0] / (nv[0] * gs[0])], w[:-1]])) / dr**2
    up = w[:-1] / dr**2
    L = sp.diags([up, main, up], [-1, 0, 1], format="csc")
    pre = 1 / (gs * rs)
    A = sp.diags(pre) @ L - sp.diags(ell**2 / (nv * rs**2))
    B = sp.diags(nv)
    vals, vecs = sla.eigs(-A, k=k, M=B, sigma=target**2, which="LM")
    om = np.sqrt(vals)
    om = np.where(om.real < 0, -om, om)
    out = []
    for j in np.argsort(om.real):
        u = vecs[:, j]
        e = np.abs(u) ** 2 * nv * r
        inn = r < R0
        frac = e[inn & (r < R0 * 0.75)].sum() / e[inn].sum()
        rms = np.sqrt((r[inn] ** 2 * e[inn]).sum() / e[inn].sum())
        sgn = np.sign(u[inn].real)
        nodes = int(
            np.sum(
                np.abs(np.diff(sgn[np.abs(u[inn]) > 1e-3 * np.abs(u[inn]).max()])) > 0
            )
        )
        d = dict(om=om[j].real, gam=-2 * om[j].imag, rms=rms, nodes=nodes, frac=frac)
        if vec:
            ez = np.where(inn, u, 0)
            dez = np.gradient(ez, dr)
            om2 = abs(om[j]) ** 2
            rho = nv * np.abs(ez) ** 2 + (
                np.abs(dez) ** 2 + ell**2 * np.abs(ez) ** 2 / r**2
            ) / (om2 * nv)
            d["rho"] = rho / (rho * r).sum() / dr
            d["r"] = r
            d["u"] = ez
        out.append(d)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fam", default="tanh")
    ap.add_argument("--K", type=float, default=1.0)
    ap.add_argument("--rc", type=float, default=40.0)
    ap.add_argument("--w", type=float, default=4.0)
    ap.add_argument("--p", type=float, default=2.0)
    ap.add_argument("--m", type=float, default=2.0)
    ap.add_argument("--ell", type=int, default=12)
    ap.add_argument("--R0", type=float, default=150.0)
    ap.add_argument("--Rmax", type=float, default=250.0)
    ap.add_argument("--dr", type=float, default=0.1)
    ap.add_argument("--target", type=float, default=0.1)
    ap.add_argument("--k", type=int, default=12)
    a = ap.parse_args()
    n = family(a.fam, a.K, a.rc, a.w, a.p, a.m)
    for x in resonances(n, a.ell, a.R0, a.Rmax, a.dr, target=a.target, k=a.k):
        if x["gam"] > -1e-9 and x["frac"] > 0.0:
            print(
                f"  omega {x['om']:.4f} gamma {x['gam']:.3e} g/w {x['gam'] / x['om']:.2e} nodes {x['nodes']} rms {x['rms']:.1f} omega*rms {x['om'] * x['rms']:.2f}"
            )


if __name__ == "__main__":
    main()
