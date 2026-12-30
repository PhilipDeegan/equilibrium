import sys

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from model import PairGauge


def geometry(n):
    m = PairGauge(n)
    pos = m.sites()
    d = pos[m.od] - pos[m.ev]
    d -= n * np.rint(d / n)
    mid = (pos[m.ev] + d / 2) % n
    C = m.C.tocsr()
    pc = np.empty((C.shape[0], 3))
    for k in range(C.shape[0]):
        b = C.indices[C.indptr[k] : C.indptr[k + 1]]
        x = mid[b]
        x = x[0] + ((x - x[0] + n / 2) % n - n / 2)
        pc[k] = x.mean(0) % n
    return m, pos, d, mid, pc


def unwrap(x, n):
    return x[0] + ((x - x[0] + n / 2) % n - n / 2)


def main():
    path = sys.argv[1]
    f = np.load(path)
    n, q, q2 = int(f["n"]), float(f["q"]), float(f["q2"])
    m, pos, d, mid, pc = geometry(n)
    blen = np.linalg.norm(d, axis=1)
    u = d / blen[:, None]
    btree = cKDTree(mid, boxsize=n)
    print(
        f"{path}: loops = connected psi1 vortex plaquettes (centres within 1.2); R = mean distance from the loop centroid in its "
        f"plane; flat = sqrt(smallest/middle variance); Q2 = psi2 on bonds within 1.5 of the loop; N2 = psi2 phase advance along the "
        f"loop / 2pi (gauge invariant, density weighted, tangent = normal x radius)"
    )
    for t, A, p1, p2 in zip(
        f["t"], f["A"], f["p1"].astype(complex), f["p2"].astype(complex)
    ):
        th = np.angle(p1)
        dd = th[m.od] - th[m.ev] - q * A
        dd = (dd + np.pi) % (2 * np.pi) - np.pi
        vk = np.nonzero(np.abs(np.rint((m.C @ dd) / (2 * np.pi))) > 0)[0]
        if len(vk) == 0:
            print(f"  t {t:5.1f}: no loops")
            continue
        P = pc[vk]
        tr = cKDTree(P, boxsize=n)
        pairs = tr.query_pairs(1.2, output_type="ndarray")
        from scipy.sparse import coo_matrix

        G = coo_matrix(
            (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(P), len(P))
        )
        nc, lab = connected_components(G, directed=False)
        sizes = np.bincount(lab)
        out = []
        for c in np.argsort(sizes)[::-1][:4]:
            if sizes[c] < 12:
                break
            X = unwrap(P[lab == c], n)
            cen = X.mean(0)
            ev_, evec = np.linalg.eigh(np.cov((X - cen).T))
            nrm = evec[:, 0]
            rel = X - cen
            inplane = rel - np.outer(rel @ nrm, nrm)
            R = np.linalg.norm(inplane, axis=1).mean()
            flat = np.sqrt(max(ev_[0], 0) / max(ev_[1], 1e-12))
            near = np.unique(np.concatenate(btree.query_ball_point(X % n, 1.5)))
            bm = unwrap(np.vstack([cen % n, mid[near]]), n)[1:]
            r = bm - cen
            r -= np.outer(r @ nrm, nrm)
            tan = np.cross(nrm, r)
            tan /= np.maximum(np.linalg.norm(tan, axis=1), 1e-12)[:, None]
            pe, po = p2[m.ev[near]], p2[m.od[near]]
            link = po * np.conj(np.exp(1j * q2 * A[near]) * pe)
            dth = np.angle(link)
            w = np.abs(pe) * np.abs(po)
            ut = np.einsum("ij,ij->i", u[near], tan) * blen[near]
            gt = np.sum(w * dth * ut) / max(np.sum(w * ut * ut), 1e-30)
            Q2 = 0.5 * np.sum(np.abs(pe) ** 2 + np.abs(po) ** 2)
            out.append(
                f"[{sizes[c]} pl, R {R:4.1f}, flat {flat:.2f}, Q2 {Q2:6.1f}, N2 {gt * R:+5.2f}]"
            )
        print(
            f"  t {t:5.1f}: {nc} clusters, {len(vk)} plaquettes; largest: {' '.join(out) if out else '(all < 12)'}",
            flush=True,
        )


if __name__ == "__main__":
    main()
