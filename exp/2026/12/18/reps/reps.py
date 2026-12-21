import itertools

import numpy as np

LATS = {
    "sc (Yee)": (
        np.eye(3),
        [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)],
    ),
    "bcc (Kelvin)": (None, [h for h in itertools.product((-1, 1), repeat=3)]),
    "fcc (rhombic dodec.)": (
        None,
        [
            v
            for v in itertools.product((-1, 0, 1), repeat=3)
            if sum(abs(x) for x in v) == 2
        ],
    ),
}


def graph(nbs):
    V = [np.array(v, float) for v in nbs]
    half = [v for v in V if tuple(v) > tuple(-v)]
    return V, half


def edge_of(v, half):
    for i, h in enumerate(half):
        if np.allclose(v, h):
            return i, 1
        if np.allclose(v, -h):
            return i, -1
    raise ValueError


def cycles(V, L):
    out = {}
    for path in itertools.product(range(len(V)), repeat=L):
        steps = [V[i] for i in path]
        if not np.allclose(sum(steps), 0):
            continue
        pts = [np.zeros(3)]
        for s in steps[:-1]:
            pts.append(pts[-1] + s)
        if len({tuple(p) for p in pts}) < L:
            continue
        if any(np.allclose(steps[i], -steps[(i + 1) % L]) for i in range(L)):
            continue
        keys = []
        for r in range(L):
            for sgn in (1, -1):
                seq = (
                    [
                        steps[(r + sgn * j) % L] * (1 if sgn == 1 else -1)
                        for j in range(L)
                    ]
                    if sgn == 1
                    else [-steps[(r - 1 - j) % L] for j in range(L)]
                )
                base = sum(seq[:0], np.zeros(3))
                p = [np.zeros(3)]
                for s in seq[:-1]:
                    p.append(p[-1] + s)
                m = min(map(tuple, p))
                keys.append(tuple(sorted(tuple(np.array(q) - np.array(m)) for q in p)))
        k = min(keys)
        out.setdefault(k, steps)
    return list(out.values())


def build(name):
    _, nbs = LATS[name]
    V, half = graph(nbs)
    faces = []
    for L in (3, 4):
        faces = cycles(V, L)
        if faces:
            break
    rho = {"sc (Yee)": 1.0, "bcc (Kelvin)": 1 / 4.0, "fcc (rhombic dodec.)": 1 / 2.0}[
        name
    ]
    return V, half, faces, rho, L


def C_of(k, half, faces):
    M = np.zeros((len(faces), len(half)), complex)
    for f, steps in enumerate(faces):
        x = np.zeros(3)
        for s in steps:
            i, sg = edge_of(s, half)
            start = x if sg == 1 else x + s
            M[f, i] += sg * np.exp(1j * k @ start)
            x = x + s
    return M


def G_of(k, half):
    return np.array([[np.exp(1j * k @ h) - 1] for h in half])


def fib(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5**0.5) * i
    return np.stack(
        [np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1
    )


def main():
    dirs = fib(200)
    dirs = dirs[dirs[:, 2] >= 0]
    print(
        "Representations at equal site density (1 site per unit volume); edge field per neighbour bond, loop field per minimal cycle;",
        flush=True,
    )
    print(
        "omega^2 = eigenvalues of C(k)^H C(k) with unit capacity and inertia; c0 from k -> 0.",
        flush=True,
    )
    for name in LATS:
        V, half, faces, rho, L = build(name)
        s = rho ** (1 / 3)
        Cs = lambda kk: C_of(kk / s, half, faces)
        dz = max(
            abs(Cs(k * 1.0) @ G_of(k / s, half)).max()
            for k in np.random.default_rng(0).uniform(-3, 3, (20, 3))
        )

        def branches(kv):
            return np.sort(np.linalg.eigvalsh(Cs(kv).conj().T @ Cs(kv)).real)

        nb = len(half)
        c0s = np.array(
            [np.sqrt(np.maximum(branches(1e-3 * d)[1:3], 0)) / 1e-3 for d in dirs]
        )
        c0 = c0s.mean()
        tr = np.array(
            [
                branches(k).sum()
                for k in np.random.default_rng(1).uniform(-4, 4, (200, 3))
            ]
        )
        print(
            f"\n{name}: {nb} bond fields, {len(faces)} loops ({L}-cycles) per site; curl.grad max {dz:.1e}; c0 {c0:.4f} (dir spread {c0s.std() / c0:.1e}); "
            f"loop-sum (trace) {tr.mean():.3f} +- {tr.std():.3f}",
            flush=True,
        )
        k0 = branches(np.array([1e-3, 2e-3, 3e-3]))
        print(
            f"  branches at k->0: static 1, photon 2, gapped {nb - 3} at omega {np.round(np.sqrt(np.maximum(k0[3:], 0)), 3)}",
            flush=True,
        )
        for kh in (0.25, 0.5, 1.0, 1.5):
            ph, sp, gp = [], [], []
            for d in dirs:
                w2 = branches(kh * d)
                nst = 1
                w = np.sqrt(np.maximum(w2, 0))
                p = w[nb - 2 - (nb - 2 - nst) + 0 :] if False else None
                photon = np.sort(w)[nst : nst + 2] if nb - nst >= 2 else np.sort(w)[-2:]
                ph.append(photon.mean() / (c0 * kh) - 1)
                sp.append((photon[1] - photon[0]) / photon.mean())
                rest = np.sort(w)[nst + 2 :]
                gp.append(rest.min() if rest.size else np.nan)
            ph, sp = np.array(ph), np.array(sp)
            print(
                f"  k h {kh:4.2f}: phase-speed error mean {ph.mean():+.4f} range [{ph.min():+.4f}, {ph.max():+.4f}] | polarisation split mean {sp.mean():.4f} max {sp.max():.4f} | lowest other branch {np.nanmin(gp) if np.isfinite(gp).any() else float('nan'):.3f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
