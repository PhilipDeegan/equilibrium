# 2026-11-29

## hydrogen_pair: unlinked swarms at M = 10 (code: `exp/2026/11/28/hydrogen_pair/`)

`hydrogen_pair/run_M10.{npz,log}`: `python3 -u hydrogen_pair.py --M 10 --swarm-M 10 --out run_M10.npz`, 30 min
(references 7.5 min, swarm 0.34 s/step at 640k e + 160k p constituents). Timing run: `time_M10.{npz,log}` (100 steps).

| | E | alpha |
|---|---|---|
| exact (relative, lattice) | -0.4556 | 5.98 |
| mean-field | -0.2541 | 22.6 |
| unlinked swarms | -0.2721 (7% below mean-field) | 17.9 (not converged) |

The swarms land near mean-field, far from the exact answer: two populations with only self-pressure, each in the
other's density, are mean-field, as expected. L1 density distance to the mean-field clouds: e 0.10, p 0.15.

Caveats:
- E is 7% below mean-field (the fixed-proton swarm was 1.4% below Copenhagen). Likely the finite-N floor and the CIC
  deposit smoothing lowering the von Weizsacker energy, more so for the narrow proton cloud (rms 0.77 a0 ~ 3 cells).
  Not checked.
- The field phases are not converged: z_p still drifting at the end (0.65 -> 0.67, -0.67 -> -0.71), z_e asymmetric
  (-0.045 vs +0.001), and the CM moved 0.15 a0 under +F (a neutral pair should not move). The relaxation scales each
  population's step by its own rms force, so it is not momentum conserving. The proton slides in a flat well (the
  mean-field softness), so alpha needs longer or a better relaxer.

## Linked rule (design, not coded)

Pair rule (electron constituent i paired to proton constituent j; each feels its own population's self-pressure plus
its partner's pull only): the energy it relaxes toward is T[rho_e] + T[rho_p]/M + <-kappa/|x_i - X_i|>. The pressures
see only the marginals; nothing resists the pairs closing up, so the minimum is collapse (same marginals, each electron
on its partner, Coulomb at the lattice cutoff). Mean-field has no correlation; this has unbounded correlation. What
holds hydrogen open is a pressure on the relative arrangement (Bohm: the quantum potential on the joint configuration).

Options: (1) test the collapse prediction (small change to `swarm_pair`); (2) a link with its own pressure on the
separation distribution d = x - X next to the population pressures (between mean-field and exact; possible reading of
the "tension canal"); (3) exact CM + relative pressures (right for two bodies, scales badly).

## Philip: only the electron is diffuse

The proton is bounded/contained; it may simply not be meant to be represented by particles at this scale. Somewhat
recursive: a bounded body whose own content is diffuse inside its bound, at its own scale. So the mean-field failure
says the proton-as-population ontology is wrong, not that a linking rule is missing. The pair-rule options above are
moot for hydrogen. Next model: the proton as one body (trajectory, mass M), the electron swarm around its actual
position. Signpost it must still meet: the reduced-mass correction (H vs D isotope shift). A static body + swarm gives
the infinite-mass answer (E = -1/2), so mu has to come from the proton's recoil or a rule.

## zeta_gue/ (README there)

Zeta zeros vs random-matrix eigenvalues for Philip: 2000 zeros (mpmath, 1 min), unfolded; GUE/GOE 400x400 x 20, bulk
unfolded by the semicircle; Poisson. Spacing var: zeros 0.150, GUE 0.175, GOE 0.274, Poisson 1.02. Small-gap slope
of the zeros follows GUE (s^3); pair correlation follows Montgomery 1 - (sin pi u/pi u)^2. Zeros slightly stiffer than
GUE at t 400-2500 (known finite-height effect).

## ihara/ (README there)

Philip: in a discrete theory primes are probably relevant. Ihara zeta of the Kelvin graph (12^3 periodic, 14-regular;
Ihara-Bass checked against brute-force non-backtracking walks to 1e-14). Lattice fails the graph RH (max non-trivial
|lambda| 13.46 vs 2 sqrt 13 = 7.21; 113x too many prime 3-cycles), integrable (86% degenerate spacings). Rewiring 10% ->
GOE; random 14-regular -> Ramanujan (7.19) with pi_L = q^L / L from L = 3. Random flux on the Kelvin edges -> GUE
(var 0.18, the zeta zeros' class). Irregularity gives repulsion; a twist (phase around loops) gives GUE.

## cavity/ (README there)

Deterministic BGS test on the Kelvin lattice (Philip: "run the deterministic cavity test"). Box 13 x 14.3 x 15.7:
Poisson (<r> 0.392); off-centre spherical obstacle (Sinai-like): GOE (0.532); plus a uniform field: GUE (0.610 at 1
flux quantum, 0.590 already at 0.1). Box + field: 0.517 (in between). No randomness: geometry gives repulsion,
circulation gives GUE. Discussion before it (memories saved): no negatives / no irrationals in a discrete space, signs
are contrasts set by context (holes, cooling, thermoelectrics), time reversal not possible (needs zero entropy); GOE vs
GUE read as no circulation sense vs a sense in the context.

## Pitch scan (pitch/, torus-knot spring coils, doubled torus r0 60 a 20 R125, 13000 ticks)
7/2, 9/2 knots and the 4/1 two-strand control all lose every turn at t 2000-3000 (followed centre line; probe
winding by 6500), independent of iota. The resonance prediction is not supported. Common factor: each threads the
meridian twice; every earlier (held) seed threaded it once. Details in pitch/README.md.

# Handover summary (moved from agent.md, 2026-12-16)

## A-1. 2026-11-29 (notes: `exp/2026/11/29/status.md`)

- Pitch scan (`exp/2026/11/29/pitch/`, README has results): the torus-knot coils 7/2 and 9/2 and the 4/1 two-strand
  control all lose every turn at t 2000-3000, whatever their winding ratio. Each passes through the tube's
  cross-section twice; the October seeds passed once and held.
- **Done 11-30 (held 8 turns to 13k, `exp/2026/11/30/pitch`):** sanity run of `knot_cpp.py` as a single-strand 8-turn coil (`--p 8 --Qt 1 --S 1`, otherwise
  `scan.sh` settings: a 20, r0 60, R125, m 0.8, xi 3.9, walk_xi, T 13000, recentre 500). It should reproduce
  10-02 N 8 (8 turns past t 11000, `exp/2026/10/02/coil`); if it does not, the copied script is at fault, not the
  double pass. ~45-60 min at 3 threads. Then count turns with `turns_followed.py ... 0.8 $PWD/state $(seq 0 1000 13000)`.
- Also today: hydrogen_pair M = 10 swarm (confirms mean-field), zeta_gue, ihara, cavity (deterministic Poisson ->
  GOE -> GUE). Philip: proton bounded, electron diffuse; no negatives / irrationals / time reversal (memories).
