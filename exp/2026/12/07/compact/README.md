# Compact gauge field (Z_N-like, float version) — first tests

Same Kelvin lattice and curl. Bond angle A (period 2 pi), bond momentum E, plaquette flux F = C A;
dA/dt = E, dE/dt = -C^T sin(F) (velocity Verlet). Small F: exactly the linear photon lattice. Gauss (G^T E) exact.
The nonlinearity is only the wrap of a finite state cycle (sin = smooth stand-in for it; integer mod-N later).

## photon.py (lambda 16, n 16, 50 periods)
| amplitude a (flux ~0.39 a) | 0.1 | 1 | 2 | 3 | 4 | 6 |
|---|---|---|---|---|---|---|
| omega shift | 0 | -0.5 % | -2 % | -4.7 % | -8.5 % | destroyed |
| kept in mode | 1.000 | 0.987 | 0.957 | 0.646 | (wrapped) | |
Photon survives while flux << pi (linear limit, softening ~a^2). Above flux ~1.2-1.4 it goes unstable
(defects.py): after a delay (90 periods at a 3.5, 25 at 4, <10 at 5) plaquettes start winding through 2 pi and the
field spreads evenly over the box (top 1 % of sites hold ~2.2 % of energy, hottest site wanders): no localised
structure forms from a strong photon.

## monopole.py: seeded monopole pair (Dirac: 2 pi flux each, string between them invisible mod 2 pi), n 24, E = 0
- Separation 10: both stay put for 150 time units (~11 photon periods), ~22 % of the energy within 2 cells of each,
  peak/mean ~1300 (core = one cell). Energy conserved to 2e-3.
- Separation 4: held ~50, then drift together (t 100) and annihilate by 150; energy goes into waves (peak/mean 6).
- Separation 2: annihilate within ~10-50.
So the compact field has native topological defects: localised, persistent when isolated, opposite ones attract and
annihilate into radiation (pair annihilation analogue). Unlike the gapped band, nothing is put in by hand except
the cycle.
Open: (1) the core is one cell (sharp, energy ~1/cell): two-scale test needed; by faces-as-anchors a core that stays
one cell under refinement is not physical, only its far field. (2) Pinning: separation 10 does not move in 150; a
lattice (Peierls) barrier or just weak attraction? A translating defect is required for a particle. (3) Defects
here are magnetic (duality of the symmetric leapfrog: which side is "electric" is a label).

## Two-scale test of the monopole pair (`mono2.py`, `mono2_x1.log`, `mono2_x3.log`)

Same physical setup (box 16 coarse cells, separation 4 coarse cells), coarse 16^3 vs refined x3 48^3, time in coarse ticks.

| | coarse | refined x3 |
|---|---|---|
| energy within 0.5 / 1 / 2 coarse cells (of one monopole's half) | 0.008 / 0.30 / 0.46 | 0.42 / 0.46 / 0.48 |
| peak / mean energy | ~500 | ~12800 |
| pair dynamics | hold ~40, annihilate by 50-60 | static all 150, no motion |

Does not converge. Refining piles the energy into a core one FINE cell wide (classical point self-energy: the total
in lattice units stays ~84 at both scales, i.e. it sits at the cell), and the dynamics are set by the separation in
cells (12 fine cells pins like the coarse separation-10 pair), not by the physical separation: lattice (Peierls)
pinning. Verdict: the compact monopole's core and motion are cell-anchored artefacts (faces-as-anchors); only its
quantised 2 pi flux and far field are resolution independent. Cause: the compact period is per plaquette, i.e. the
nonlinearity acts at the cell scale, so it can never converge to a finite physical structure.

Note (Philip 12-07: "there are no monopoles in reality"): these are the magnetic monopoles of compact U(1) lattice
gauge theory (Polyakov), a known feature of compact lattice formulations; none observed in nature (MoEDAL, cosmic-ray
searches; Cabrera 1982 single unconfirmed event). So a rule that makes them is a strike against it, not a particle
candidate; their non-convergence is consistent with reality. The symmetric leapfrog cannot tell electric from
magnetic: the real asymmetry (quantised sources only on the E side) must come from the rule, a constraint on any
nonlinearity we add.
