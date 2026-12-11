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
