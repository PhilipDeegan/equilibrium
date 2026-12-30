import argparse

import numpy as np

D = np.radians


def share_ideal(d):
    return np.cos(d) ** 2


def share_lattice(d):
    A, B, Cc = 0.5607, 0.4785, -0.0393
    return 0.739 * np.clip(A + B * np.cos(2 * d) + Cc * np.cos(4 * d), 0, None)


def run(a, b, N, rng, relay, share, lam_spread=None, order="random"):
    lam = (
        rng.uniform(0, np.pi, N)
        if lam_spread is None
        else rng.normal(0, D(lam_spread), N)
    )
    uA, uB = rng.uniform(0, 1, N), rng.uniform(0, 1, N)
    sA_first = (
        rng.uniform(0, 1, N) < 0.5 if order == "random" else np.full(N, order == "A")
    )
    if not relay:
        cA = uA < share(lam - D(a))
        cB = uB < share(lam - D(b))
        return cA, cB
    cA = np.zeros(N, bool)
    cB = np.zeros(N, bool)
    f = sA_first
    cA[f] = uA[f] < share(lam[f] - D(a))
    canal = np.where(cA[f], D(a), D(a) + np.pi / 2)
    cB[f] = uB[f] < share(canal - D(b))
    g = ~f
    cB[g] = uB[g] < share(lam[g] - D(b))
    canal = np.where(cB[g], D(b), D(b) + np.pi / 2)
    cA[g] = uA[g] < share(canal - D(a))
    return cA, cB


def stats(name, relay, share, N, seed, lam_spread=None, order="random"):
    rng = np.random.default_rng(seed)
    E = lambda a, b: (lambda c: np.mean(np.where(c[0] == c[1], 1.0, -1.0)))(
        run(a, b, N, rng, relay, share, lam_spread, order)
    )
    agree = lambda a, b: (lambda c: np.mean(c[0] == c[1]))(
        run(a, b, N, rng, relay, share, lam_spread, order)
    )
    S = E(0, 22.5) - E(0, 67.5) + E(45, 22.5) + E(45, 67.5)
    p30 = agree(0, 30)
    merm = np.mean([agree(x, y) for x, y in ((0, 120), (120, 240), (0, 240))])
    margB = [
        np.mean(run(a, 0, N, rng, relay, share, lam_spread, order)[1])
        for a in (0, 30, 45, 90)
    ]
    print(
        f"  {name:<44} CHSH S {S:+.3f} | agree at 30 deg {p30:.4f} | agree, settings 0/120/240 differing {merm:.4f} | "
        f"B click rate (b 0) vs A setting 0/30/45/90: "
        + " ".join(f"{m:.4f}" for m in margB)
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=2_000_000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    print(
        f"relay: pair shares a canal orientation (hidden, uniform unless stated); each side = grid at its setting + type-B receiver "
        f"(click iff own stored context u < transmitted share; step 1: clicks = share); outcome +-1 = click / no click; {a.N} pairs "
        f"per setting pair. Bounds: local CHSH <= 2, QM 2 sqrt 2 = 2.828; 30 deg local <= 2/3 (QM 3/4); 0/120/240 local >= 1/3 (QM 1/4)"
    )
    stats("no relay (local, ideal grid)", False, share_ideal, a.N, a.seed)
    stats("relay, ideal grid", True, share_ideal, a.N, a.seed)
    stats(
        "relay, ideal grid, A always first", True, share_ideal, a.N, a.seed, order="A"
    )
    stats(
        "relay, lattice grid law (step 1a, imperfect)", True, share_lattice, a.N, a.seed
    )
    stats("no relay, lattice grid law", False, share_lattice, a.N, a.seed)
    stats(
        "relay, ideal, canal pre-oriented (spread 20)",
        True,
        share_ideal,
        a.N,
        a.seed,
        lam_spread=20,
        order="A",
    )
    stats(
        "no relay, ideal, canal pre-oriented (spread 20)",
        False,
        share_ideal,
        a.N,
        a.seed,
        lam_spread=20,
        order="A",
    )


if __name__ == "__main__":
    main()
