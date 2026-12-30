import argparse

import numpy as np

R = np.radians


def response(N, K, dt, taus, ndelta):
    d = np.linspace(-np.pi, np.pi, ndelta, endpoint=False)
    psi = np.zeros((ndelta, N))
    psi[:, 0] = d
    out = np.zeros((len(taus), ndelta))
    t = 0.0
    k = 0
    for i, tau in enumerate(taus):
        while t < tau - 1e-12:
            s = np.zeros_like(psi)
            s[:, 1:] += np.sin(psi[:, :-1] - psi[:, 1:])
            s[:, :-1] += np.sin(psi[:, 1:] - psi[:, :-1])
            s[:, 0] = 0
            psi += dt * K * s
            t += dt
            k += 1
        out[i] = psi[:, -1]
    return d, out


def outcomes(lam2, set_first, set_second, u1, u2, take, d, g):
    s1 = np.cos(0.5 * lam2 - R(set_first)) ** 2
    c1 = u1 < s1
    target = np.where(c1, 2 * R(set_first), 2 * R(set_first) + np.pi)
    delta = np.angle(np.exp(1j * (target - lam2)))
    gi = np.interp(delta, d, g, period=2 * np.pi)
    psiB = np.where(take, lam2 + gi, lam2)
    c2 = u2 < np.cos(0.5 * psiB - R(set_second)) ** 2
    return c1, c2


def stats(lam_rng, d, g, M, eta, label):
    rng = np.random.default_rng(lam_rng)

    def pair(a, b):
        lam2 = rng.uniform(0, 2 * np.pi, M)
        u1, u2, f = (
            rng.uniform(0, 1, M),
            rng.uniform(0, 1, M),
            rng.uniform(0, 1, M) < 0.5,
        )
        take = rng.uniform(0, 1, M) < eta
        cA = np.zeros(M, bool)
        cB = np.zeros(M, bool)
        x, y = outcomes(lam2[f], a, b, u1[f], u2[f], take[f], d, g)
        cA[f], cB[f] = x, y
        x, y = outcomes(lam2[~f], b, a, u2[~f], u1[~f], take[~f], d, g)
        cB[~f], cA[~f] = x, y
        return cA, cB, take

    E = lambda a, b: (lambda c: np.mean(np.where(c[0] == c[1], 1.0, -1.0)))(pair(a, b))
    ag = lambda a, b: (lambda c: np.mean(c[0] == c[1]))(pair(a, b))
    S = E(0, 22.5) - E(0, 67.5) + E(45, 22.5) + E(45, 67.5)
    mer = np.mean([ag(0, 120), ag(120, 240), ag(0, 240)])
    mB = [np.mean(pair(a, 0)[1]) for a in (0, 30, 45, 60, 90)]
    print(
        f"  {label:<30} S {S:+.3f} | agree 30 {ag(0, 30):.4f} | 0/120/240 {mer:.4f} | B rate vs A setting 0/30/45/60/90: "
        + " ".join(f"{m:.4f}" for m in mB)
        + f" (spread {max(mB) - min(mB):.4f})",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=24)
    ap.add_argument("--K", type=float, default=1.0)
    ap.add_argument("--dt", type=float, default=0.2)
    ap.add_argument("--M", type=int, default=1_000_000)
    ap.add_argument("--ndelta", type=int, default=1441)
    a = ap.parse_args()
    trel = (2 * a.N / np.pi) ** 2 / a.K
    fr = [0, 0.03, 0.1, 0.3, 1, 3]
    taus = [f * trel for f in fr]
    d, out = response(a.N, a.K, a.dt, taus, a.ndelta)
    print(
        f"canal: band of {a.N} links joining the two ends, each link an orientation (angle mod 180, carried as twice the angle); "
        f"neighbours pull to align (overdamped twist, stiffness K {a.K}); the pair source makes the whole band one random orientation "
        f"(isotropic across runs); first side's take (click -> its setting, no click -> perpendicular) clamps its end; the far end "
        f"is read after delay tau; band settle time ~ (2N/pi)^2/K = {trel:.0f}. Loss: no take -> no clamp."
    )
    for f, g in zip(fr, out):
        resid = np.abs(np.angle(np.exp(1j * (g - d)))).max()
        stats(
            1,
            d,
            g,
            a.M,
            1.0,
            f"delay {f:>4} x settle (far end {np.degrees(resid) / 2:5.1f} deg max off target)",
        )
    print("  with loss (take only 70 % of runs), far end fully settled:")
    stats(2, d, out[-1], a.M, 0.7, "delay 3 x settle, eta 0.7")


if __name__ == "__main__":
    main()
