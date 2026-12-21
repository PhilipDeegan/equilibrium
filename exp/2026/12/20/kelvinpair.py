import argparse

import numpy as np

HEX = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
LINKS = np.array(
    [[1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1], [2, 0, 0], [0, 2, 0], [0, 0, 2]]
)
WSTAR = np.array([3, 3, 3, 3, 1, 1, 1], dtype=float)


def link_index(v):
    v = np.asarray(v)
    for i, l in enumerate(LINKS):
        if np.array_equal(v, l):
            return i, 1
        if np.array_equal(v, -l):
            return i, -1
    raise ValueError(v)


def triangles():
    tri = []
    for s in ([2, 0, 0], [0, 2, 0], [0, 0, 2]):
        s = np.array(s)
        for h1 in HEX:
            h2 = s - h1
            if np.abs(h2).max() == 1 and np.all(np.abs(h2) == 1):
                tri.append((h1.copy(), h2.copy(), s.copy()))
    return tri


TRI = triangles()
assert len(TRI) == 12


def legs():
    out = []
    for h1, h2, s in TRI:
        lg = []
        for start, v, sign in (
            (np.zeros(3, int), h1, 1),
            (h1, h2, 1),
            (np.zeros(3, int), s, -1),
        ):
            i, o = link_index(v)
            base = start if o == 1 else start + v
            lg.append((i, base, sign * o))
        out.append(lg)
    return out


LEGS = legs()


def bloch_D(k):
    D = np.zeros((12, 7), dtype=complex)
    for t, lg in enumerate(LEGS):
        for i, base, sg in lg:
            D[t, i] += sg * np.exp(1j * np.dot(k, base))
    return D


def omegas(k, dt):
    D = bloch_D(k)
    Wm = np.diag(1 / np.sqrt(WSTAR))
    M = Wm @ D.conj().T @ D @ Wm
    lam = np.sort(np.linalg.eigvalsh(M))
    if dt == 0:
        return np.sqrt(np.clip(lam, 0, None))
    s = dt * np.sqrt(np.clip(lam, 0, None)) / 2
    return np.where(s <= 1, 2 * np.arcsin(np.clip(s, 0, 1)), np.nan) / dt


def physical_speed(k, dt):
    w = np.sort(omegas(k, dt))
    return w[1:3] / np.linalg.norm(k)


def cubic_omega(k, dt):
    s2 = np.sum(np.sin(np.asarray(k) / 2) ** 2) * 4
    if dt == 0:
        return np.sqrt(s2)
    return 2 * np.arcsin(min(dt * np.sqrt(s2) / 2, 1)) / dt


def main():
    ap = argparse.ArgumentParser()
    a = ap.parse_args()
    k0 = 1e-3
    c_bcc = physical_speed(np.array([k0, 0, 0]), 0)[0]
    dirs = {"axis": (1, 0, 0), "face": (1, 1, 0), "body": (1, 1, 1), "odd": (3, 2, 1)}
    hb = (4 / 2) ** (1 / 3)
    print(
        f"kelvinpair: coupled pair on the Kelvin (BCC) lattice by exact incidence: push on the 7 links per site (4 hex, 3 square), "
        f"circulation on the 12 triangles per site (2 hex + 1 square), link weights 3:1 (Kelvin face/link ratio), triangles "
        f"uniform. Exact mode frequencies from the Bloch matrix. Coordinates: hex link (1,1,1), square link (2,0,0); "
        f"density-matched spacing h = (volume per site)^(1/3) = {hb:.4f}. Long-wave speed {c_bcc:.5f}; spectrum per site: 1 zero (gradient), 2 transverse acoustic, 4 optical (gap ~2.0-2.3).",
        flush=True,
    )
    Mx = 0
    for kx in np.linspace(0, np.pi, 9):
        for ky in np.linspace(0, np.pi, 9):
            for kz in np.linspace(0, np.pi, 9):
                Mx = max(Mx, omegas(np.array([kx, ky, kz]), 0).max())
    print(
        f"  max mode rate (dt -> 0) {Mx:.4f}: stability limit dt < {2 / Mx:.4f}; Courant c dt/h at the limit {c_bcc * 2 / Mx / hb:.4f} "
        f"(cubic: 1/sqrt3 = 0.5774)",
        flush=True,
    )
    print(
        "  with time step: dt at the same fraction of each lattice's limit as the cubic runs (0.866 of limit):",
        flush=True,
    )
    for name, dv in {"axis": (1, 0, 0), "face": (1, 1, 0), "body": (1, 1, 1)}.items():
        u = np.array(dv, float) / np.linalg.norm(dv)
        dtK = 0.866 * 2 / Mx
        kk = 2 * np.pi / (64 * hb)
        aK = -(physical_speed(u * kk, dtK)[0] / c_bcc - 1) / (2 * np.pi / 64) ** 2
        kc = 2 * np.pi / 64
        aC = -(cubic_omega(u * kc, 0.5) / kc - 1) / kc**2
        print(f"    {name}: Kelvin a = {aK:+.5f}, cubic a = {aC:+.5f}", flush=True)
    print(
        "  spatial-only (dt -> 0) relative speed error of the slower transverse branch, dv/v = -a (k h)^2, h density-matched; "
        "cubic for comparison (h = 1):",
        flush=True,
    )
    for name, dv in dirs.items():
        u = np.array(dv, float) / np.linalg.norm(dv)
        rows = []
        for n in (64, 32, 16, 8, 4):
            kk = 2 * np.pi / (n * hb)
            sp = physical_speed(u * kk, 0)
            dvv = sp / c_bcc - 1
            kc = 2 * np.pi / n
            dvc = cubic_omega(u * kc, 0) / kc - 1
            rows.append((n, dvv, dvc))
        aB = -rows[0][1][0] / (2 * np.pi / 64) ** 2
        aB2 = -rows[0][1][1] / (2 * np.pi / 64) ** 2
        aC = -rows[0][2] / (2 * np.pi / 64) ** 2
        print(
            f"    {name}: Kelvin a = {aB:.5f} / {aB2:.5f} (two polarisations), cubic a = {aC:.5f} | at n cells per wavelength: "
            + " ".join(
                f"n{r[0]}: K {r[1][0]:+.1e}/{r[1][1]:+.1e} C {r[2]:+.1e}" for r in rows
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
