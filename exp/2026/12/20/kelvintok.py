import argparse

import numpy as np
from kelvinpair import LEGS, LINKS, WSTAR


def shift(F, s, b):
    t = (s + int(b[0])) % 2
    o = [(s + int(b[c]) - t) // 2 for c in range(3)]
    return np.roll(F[t], shift=(-o[0], -o[1], -o[2]), axis=(0, 1, 2))


def rdiv(x, q, mode, R):
    if mode == "exact":
        return x / q, R
    if mode == "away":
        return np.sign(x) * ((np.abs(x) + q // 2) // q), R
    t = x + R
    k = np.floor_divide(t + q // 2, q)
    return k, t - k * q


class KPair:
    def __init__(self, n, mode="exact"):
        self.n = n
        self.mode = mode
        dt = float if mode == "exact" else np.int64
        self.p = [np.zeros((7,) + n, dtype=dt) for _ in range(2)]
        self.C = [np.zeros((12,) + n, dtype=dt) for _ in range(2)]
        self.Rp = [np.zeros((7,) + n, dtype=np.int64) for _ in range(2)]
        self.Rc = [np.zeros((12,) + n, dtype=np.int64) for _ in range(2)]

    def curl(self, p):
        out = []
        for s in range(2):
            c = []
            for lg in LEGS:
                acc = 0
                for i, base, sg in lg:
                    acc = acc + sg * shift([p[0][i], p[1][i]], s, base)
                c.append(acc)
            out.append(np.stack(c))
        return out

    def curlT(self, C):
        out = []
        for s in range(2):
            acc = [0] * 7
            for t, lg in enumerate(LEGS):
                for i, base, sg in lg:
                    acc[i] = acc[i] + sg * shift(
                        [C[0][t], C[1][t]], s, -np.asarray(base)
                    )
            out.append(np.stack(acc))
        return out

    def step(self):
        cp = self.curl(self.p)
        for s in range(2):
            q, self.Rc[s] = rdiv(-cp[s], 2, self.mode, self.Rc[s])
            self.C[s] = self.C[s] + q
        g = self.curlT(self.C)
        for s in range(2):
            for i in range(7):
                den = int(2 * 2 * WSTAR[i])
                k, self.Rp[s][i] = rdiv(g[s][i], den, self.mode, self.Rp[s][i])
                self.p[s][i] = self.p[s][i] + 2 * k

    def energy(self):
        e = 0.0
        for s in range(2):
            e += (
                float((WSTAR[:, None, None, None] * self.p[s].astype(float) ** 2).sum())
                / 2
            )
            e += float((self.C[s].astype(float) ** 2).sum()) / 2
        return e

    def efield(self, pol):
        lv = LINKS.astype(float)
        w = WSTAR / 2
        Mt = (w[:, None, None] * lv[:, :, None] * lv[:, None, :]).sum(0)
        out = []
        for s in range(2):
            proj = np.tensordot(w * (lv @ pol), self.p[s].astype(float), axes=(0, 0))
            out.append(proj)
        return out, float(pol @ Mt @ pol)


def launch(P, prof, pol, K):
    n = P.n
    for s in range(2):
        for i, l in enumerate(LINKS):
            x = 2 * np.arange(n[0]) + s + l[0] / 2
            a = K * prof(x) * float(np.dot(pol, l))
            arr = np.broadcast_to(a[:, None, None], n).copy()
            if P.mode == "exact":
                P.p[s][i] = 0 * P.p[s][i]
                Ai = arr
            else:
                Ai = np.rint(arr).astype(np.int64)
            if s == 0 and i == 0:
                A = [[None] * 7, [None] * 7]
            A[s][i] = Ai
    Ap = [np.stack(A[0]), np.stack(A[1])]
    c = P.curl(Ap)
    for s in range(2):
        P.C[s] = P.C[s] + c[s]


def xs(n):
    return [2 * np.arange(n[0]) + s for s in range(2)]


def profile(P, pol):
    x = np.concatenate([2 * np.arange(P.n[0]) + s for s in range(2)])
    v = np.concatenate(
        [P.p[s][5].astype(float).mean(axis=(1, 2)) / 2 for s in range(2)]
    )
    o = np.argsort(x)
    return x[o].astype(float), v[o]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode")
    a = ap.parse_args()
    pol = np.array([0.0, 1.0, 0.0])
    c = 0.70711
    dt = 0.5
    if a.mode == "resol":
        print(
            "kelvintok resol: unrounded Kelvin pair, Gaussian vector-potential band (width w in hex-link x-spacing units = 1 per "
            "sublattice step) along x, C launched from it, push 0; travels 20 widths; error = rms(E_y profile - continuum "
            "d'Alembert split), after best scale and shift",
            flush=True,
        )
        prev = None
        for w in (4, 8, 16, 32, 64):
            D = 20 * w
            nx = int((2 * D + 14 * w) / 2)
            n = (nx, 1, 1)
            x0 = nx
            P = KPair(n, "exact")
            launch(P, lambda x: np.exp(-((x - x0) ** 2) / (2 * w * w)), pol, 1.0)
            steps = int(round(D / (c * dt)))
            for _ in range(steps):
                P.step()
            X, E = profile(P, pol)
            t = steps * dt
            gp = lambda xx: -(xx) / (w * w) * np.exp(-(xx**2) / (2 * w * w))
            best = None
            for sh in np.linspace(-1.5, 1.5, 121):
                ref = gp(X - x0 - c * t - sh) - gp(X - x0 + c * t + sh)
                sc = (E * ref).sum() / (ref * ref).sum()
                err = np.sqrt(((E - sc * ref) ** 2).sum() / ((sc * ref) ** 2).sum())
                if best is None or err < best[0]:
                    best = (err, sh, sc)
            o = f" (x{prev / best[0]:.2f})" if prev else ""
            prev = best[0]
            print(
                f"  w {w} ({steps} steps): shape error {best[0]:.3e}{o}, offset {best[1]:+.3f}",
                flush=True,
            )
    if a.mode == "int":
        print(
            "kelvintok int: integer Kelvin pair (many tokens per link; push moves by whole tokens; circulation integer), "
            "same band (w 16), vs unrounded: shape error, energy drift, position lag of the + half (sites along x in "
            "sublattice steps)",
            flush=True,
        )
        w = 16
        nx = 512
        n = (nx, 1, 1)
        x0 = nx
        for K in (1e3, 1e4, 1e5):
            runs = {m: KPair(n, m) for m in ("exact", "away", "carry")}
            for P in runs.values():
                launch(P, lambda x: np.exp(-((x - x0) ** 2) / (2 * w * w)), pol, K * w)
            e0 = {m: P.energy() for m, P in runs.items()}
            out = []
            for k in range(1, 1601):
                for P in runs.values():
                    P.step()
                if k in (400, 1600):
                    X, Ex = profile(runs["exact"], pol)
                    rp = X > x0
                    cx = (X[rp] * Ex[rp] ** 2).sum() / (Ex[rp] ** 2).sum()
                    res = [f"exact E {runs['exact'].energy() / e0['exact'] - 1:+.1e}"]
                    for m in ("away", "carry"):
                        _, Ei = profile(runs[m], pol)
                        err = np.sqrt(((Ei - Ex) ** 2).sum() / (Ex**2).sum())
                        ci = (X[rp] * Ei[rp] ** 2).sum() / (Ei[rp] ** 2).sum()
                        res.append(
                            f"{m}: err {err:.3e} E {runs[m].energy() / e0[m] - 1:+.1e} lag {cx - ci:+.3f}"
                        )
                    out.append(f"step {k}: " + "; ".join(res))
            print(f"  K {K:g}: " + " | ".join(out), flush=True)


if __name__ == "__main__":
    main()
