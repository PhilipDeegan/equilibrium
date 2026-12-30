# 2026-12-08

Plan (agent.md A-6 "Next for A (12-08)"): review old DST circulation-transport rules against the flow-rule requirements, then the test sequence.

## pair/ — pair field + gauge lattice (Philip: retest the walk idea now that the automaton is relational)

`model.py` PairGauge: gauge lattice (A on bonds, E conjugate, B = C A on plaquettes; today's photon when psi = 0) +
pair amplitude psi on all sites (even + odd; complex used as a tool = real pair with quarter-turn i), coupled only
through bond relations psi_o vs e^{iqA} psi_e (relational, gauge covariant). H = E^2/2 + (CA)^2/2 + kappa sum_b
|psi_o - e^{iqA} psi_e|^2 + g/2 sum (|psi|^2 - n0)^2. RK4. Checks (8^3 random state, 200 steps): energy 2e-4, norm
2e-5, Gauss d(G^T E) = q d|psi|^2 to 3e-5 (charge = pair density, exact up to integrator).
- gap.py: photon in a uniform background: omega^2 = omega_0^2 + 2 kappa q^2 n0 to <0.4 % (6 cases): light gets a gap
  exactly where the pair field is present (the "context with a gap"), unchanged where it is absent (q 0).
- ring.py (48^3, R 10, xi 3.16, benchmark speed 0.262):
  - q 0 (neutral, dt 0.02, energy 0.9 %): persists 60, travels 17 cells at 0.299, radius 10.2 -> 11.1. The walk's
    self-propelled ring, reproduced in the relational gauge form.
  - charged, A = 0 start: unscreened current rings the medium (B spreads, 19 % near core). Guessed flux-tube A:
    too concentrated, radiates. Gauge field relaxed with psi frozen (--relaxA): B confined to the core (86-98 %
    within 2 xi), i.e. the flux tube is the circulation's own product (magnetism downstream of rotation).
  - but charged rings shrink: q 0.2 (type II, lambda/xi 1.12) travels at 0.276 with B staying confined (0.86-0.94)
    while R 10.2 -> 5.6; q 0.4 (type I, 0.56) shrinks and collapses by ~t 40 (flux escapes). Reading: the neutral
    ring is held at fixed R by its conserved impulse (unscreened flow ~R^2); screening removes that, so line tension
    shrinks the loop. A persistent charged loop needs something opposing tension: twist / linked flux (helicity,
    spheromak-like) or current along the loop (vortons, Davis-Shellard 1988).
- Mapping made explicit (Philip 12-08: electron structure much less certain than the proton's):
  gauge lattice = light (tested); pair field = STAND-IN for the substrate's circulation carrier (not electrons);
  q = how strongly its circulation drives B; vortex ring = candidate for the PROTON's bounded loop (tension, size by
  balance). Electron: not modelled here. Caveat: a charged (q != 0) uniform background gaps light everywhere, so it
  cannot be the vacuum; the coupled medium can only be a local context.
- spin_inventory.md: 26 spin reproducibles (counts, moments, exclusion, rotation, bookkeeping, correlation, transport) stated as observations + what DST must produce (Philip: no spinors).
- Scope (Philip): hemisphere imbalance / feeding layouts / two-cell flow discussed for the proton-like loop only; not assumed for electrons (structure and relaxation uncertain).
- pair/collide.py (Philip: photon-to-loop is context, not a rule -> scan): weak pair background (stand-in context;
  q 0.3, n0 0.2, g 1, xi 2.2, light gap 0.19), two circular packets lambda 8 head-on, n 32; loops counted as
  plaquettes the gauge-invariant pair phase winds around (topology -> closed loops / pairs only).
  Thresholds (amplitude, loops appear): single packet 1.9; collision with the same lab rotation sense (total
  angular momentum along the axis 2 units, spins add) 1.8; opposite lab rotation (total 0) 1.7. Below: medium dips
  (min density 0.2-0.3 n0) and recovers. Collision loops form at the meeting point (t ~12.5) and annihilate within
  ~5 (net-zero rotation case cleanest: one burst, then nothing). So the meeting itself forces circulation below the
  one-photon threshold, most easily with zero net angular momentum; loops do not persist (cf. charged rings shrink).
  Coarse: counts every 2.5, n 32, xi 2.2 cells; two-scale and larger boxes not done.
- collide.py refined x1.5 (n 48, same physics: xi 3.35, gap 0.126, lambda 12; collide_s15.log): thresholds single
  1.9 (coarse 1.9), opposite lab rotation / net 0: 1.7 (1.7), same / spins add: 1.7 (coarse 1.8). Loops at the
  meeting and gone within ~5 at both resolutions. Converged to the 0.1 scan step: collision forces loops below the
  one-photon threshold, a context property, not a cell artefact. The net-0 vs spins-add difference (0.1) is within
  resolution: not established.

# Handover summary (moved from agent.md, 2026-12-16)

## A-7. 2026-12-08/09 (notes: `exp/2026/12/08/status.md`, `exp/2026/12/09/status.md`; spin inventory `exp/2026/12/08/spin_inventory.md`)

- pair/ model (12-08, `exp/2026/12/0{8,9}/pair/model.py`, `model2.py`): gauge lattice + pair amplitude on sites,
  coupled only via bond relations (relational, gauge covariant); STAND-IN circulation carrier, not electrons.
  Light gap exactly 2 kappa q^2 n0 where the pair field sits (so a charged background cannot be the vacuum).
  Neutral ring persists + self-propels (0.30 vs 0.26 benchmark); B relaxes into the vortex core (flux from
  circulation); charged rings shrink (screened, line tension).
- collide.py: head-on photons in a weak pair background nucleate loop pairs below the one-photon threshold;
  thresholds converge under uniform x1.5 refinement (no AMR / prolongation): single 1.9, net-0 angular momentum
  1.61-1.63, spins-add 1.68-1.73 (gap persists). angle.py: collisions help at all angles; (1 - cos) test confounded
  by lattice direction and lambda.
- vorton.py (two components, second confined in the core winding N along the loop): any N >= 2 stops collapse
  (N 0 collapses by t 40); seeded R 6/10/14 at N 4 breathe near their seeds, R 6 (~core) fails = floor; no
  preferred size at this resolution.
- Discussion (memory): spin inventory (26 reproducibles, no spinors), positronium 1:3, handedness vs orientation
  (two circulations), hemisphere imbalance limits (EDM), binding signposts (positronium, virial), alpha as a product.

### 12-10 (notes `exp/2026/12/10/status.md`, code `exp/2026/12/10/pair/`, vorton.py gained --ex --tilt --off + centroid/axes readout)
- Resolution check done (below): loop behaviour converged s 1 -> 1.5; s 2 skipped (would only confirm).
- Floor (s 1): N 4 from R 6 settles at R 4.2 +- 0.3 (centroid distance ~4.6) t 150-400, psi2 re-gathers 0.63 -> 0.75 = persistent.
  Seeded at R 4 it breaks up (reached by path, not by seeding). N 2 at R 6 holds 6.1-6.9, no shrink; N 6 at R 6 breaks up.
  Floor depends on N (winding per perimeter).
- Imposed vs produced (Philip 12-10): rule, psi2 confinement params, loop topology and N are imposed; size dynamics produced.
  Imposed start is not wrong (no perfect circles, unlikely states); test whether the end state is an attractor.
  psi2 has q2 0: light cannot make it, so collisions never produce a psi2-carrying loop (q2 != 0 collide test = open).
- Basin (t 250): tilt 30 / offset 6 follow the R 6 path to the floor (no lattice anchoring, but rigid moves only).
  Ellipse 9 x 6 still oscillating in shape (axes ~9 x 4 <-> 5.5 x 4.7), R 8 at 5.8 drifting down slowly; psi2 0.80 both.

### TODO 12-10 (superseded by A-8)
0. DONE 12-11. Basin, continue: R 8 circle and ellipse 9 x 6 (--ex 1.5 --R 6) at N 4 to t 600, both at once on 3 threads each
   (~35-40 min): reach the R ~4.2 floor (attractor) or hold a second state (~6)? Then optionally q2 != 0 collide test.
1. Resolution check of the loop results (Philip 12-09: non-convergence could point to irreducible complexity):
   thread the pair kernels (numba, ~30 min work, ~6-8x on 8 cores), add --s scaling to vorton.py (as collide.py:
   kappa x s, g/g2/g12 / s, q x s^-1.5, lengths and times x s, dt / s), then compare R/s vs t/s at s 1, 1.5 (2 if
   affordable) for: N 0 collapse time, N 4 R 10 breathing period/amplitude, R 6 floor, R 14 settle vs breathe.
   Converged -> model property; changing with each refinement -> coarse level misses it / irreducible.
   DONE 12-10 (s 1 vs 1.5, numba 6 threads, exp/2026/12/10/status.md): all four converged; R 6 only statistically
   (path splits after t/s 60, same range/end/psi2 retention: chaotic, not a resolution trend). s 2 not run.
2. Then: C++ port only if the rule becomes the working one (kelvin::Levels, AMR path).
