# 2026-12-06

## Rotor-router on Kelvin cells (automaton/, README has the table)
- Abelian network (counts, not order) = order independent by construction; confirmed: seq/FIFO/LIFO identical.
- Aggregation is a Euclidean ball: boundary width ~1-4 units as r 14 -> 66 (hop ball stays a polyhedron, 1.38).
  Isotropy from a deterministic local rule with no symmetric rule; pointer order sets only roughness.
- Pointer has 14 states (direction in history), not binary. Next: odometer vs Green's function, binary encoding.
- Binary monomer-dimer slides: a created pair either glides (neutral, ballistic, no trail) or re-annihilates, and
  which depends on which monomer moves first. As a single 4-cell cluster event the glider is order free.
- Pair move = 4-cell swap with a touching column pair: 14 jump vectors with only the column's 3-fold symmetry. The
  background sets the directions a mover can take (columnar vacuum = anisotropic). Isotropy needs a mixed background.
- Union over the 4 column orientations = all 26 simple-cubic jumps (O_h): a mixed background restores the lattice's
  full symmetry for movers. Not built: the mixed background itself (walls, crossing).
- Domain walls: holes needed exactly when orientations differ in the wall-normal component, one per wall cell,
  not removable locally (n 16, free width 0-2); opposite kinds on the two walls (capacitor). Gauss as the conserved
  pair flux of bipartite dimers: the binary pattern carries a flux, its jumps are charge.
- Odometer = continuum point-source potential: 1/r coefficient to 1e-4 from r 4 to the rim, no free parameter;
  finite at the origin (cell sets the core). 1/r is an output of the count rule.

- E1 reach (reach.py): columnar background frozen (no contractible rearrangement): one forced junction -> string around
  the torus (n pairs). Disordered background: one junction 2-4 pairs, reach <= 1.7 cells, box independent; coherent
  block halo ~ 0.7 side + 0.5 (~N^(1/3)), ~2.7 pairs re-paired per junction. Background (context) sets reach.
- Spark gap (spark.py): ordered gap between disordered electrodes is a diode (one polarity never crosses, P up to 16);
  strings cross all together, one changed pair per gap layer, directed paths; threshold ~ g/2 + 2.3 (linear by
  construction of the costs). "Knowing" untested: solver is global. Next: local leader/streamer growth vs optimum.
- Maze (maze.py): rotor flooding reaches 74-95 % of a maze with its first token, all of it by 10; dead ends return
  their tokens; net flow = Kirchhoff to ~1 token in 4000; dissipation = R_eff (Thomson minimum) to 1e-5. Local rule,
  global least-resistance flow. 4pi already in the odometer (Green's function); mu0 candidate = pointer memory.
- Magnetism: rotor pointer phase cannot wind (odometer single valued) -> no vortex; inductance test (inductance.py):
  after moving the exit the error falls as 1/k with no time constant, history = any scrambled state -> rotor purely
  resistive, not mu0. Remaining: pair-flip loop sense (dimer magnetic term), charge around a loop (Ampere); both, and
  the polarization halo, need a local pair-flip rule: next build.
- Local pair-flip model (flips.py): defects without a gradient flood the box and leave a third of it rewritten (vs 3
  pairs optimal); with the reference preference as gradient, one junction resolves at the optimum, many trap each
  other; all order dependent. A field needs a gradient; pure descent traps. Next: gradient + rotor exploration.
- Persistence (persist.py): the defects the gradient rule "trapped" are exact periodic local cycles (period 16 single
  slides = 2 x 8 hex faces, 2-8 cells, rest untouched). Particle candidate: next, does context change the period.
- Mover catalog (movers.py): the 4-cell missing-pair excitation has many speeds per background and K = 2P. Scope
  (Philip): light is macro (~5e37 cells/wavelength); few-cell movers/cycles test rule-level relations only, light
  and particles belong in the coarse model fed by rule statistics.
- Direction (angles.py): averaging rule's direction error ~1 unit at all sizes (relative ~1/L, sharpest when coarse);
  counting rule (hop ball) keeps ~0.36 forever. Level-0 operators should average; direction correction ~ 1 cell / L.
- Leftover n 24 reach loop (still running after the 12-06 kill of one seed) stopped; its seeds 0-1 confirm the halo
  ~0.5 side + 0.6 (n 16 side 5 was box-limited).
- Ladder L 1, 3, 9 (ladder.py): rotor is scale consistent; corrections are one function of distance in own cells
  (3 % within 3 cells, < 1 % from 4, ~1e-3 by 10), rim ~1 cell. Sizing: L0.L <= R_feature / 4 (1 %) or / 10 (1e-3).
- Photon discussion (no runs): rotating core, radius hbar/p = lambda/2pi, K switches per turn -> E = K nu; package does
  not spread, spread = ensemble of endpoints; endpoint = allowed set from the obstacle (slit = participant, its charge
  profile; Duane momentum transfer, biprisms, Kirchhoff screen an idealisation valid for wide slits) x receiver state
  (history of accepted photons; Purcell, saturable absorbers). Rule-level test owed: non-relaxing rule with a rotating
  pattern, advance per turn independent of turn rate.
- Reversible totalistic search (fredkin.py): 16 384 rules, 0 compact movers; compact = f(1..3)=0 flickers in place; propagating rules spread as shells (excluded by the cap).
- Shell rules (shells.py, bulk.py): front = hop polyhedron (t, 0.866t, 0.707t); bulk keeps 12-24 % anisotropy to t 30 in the polyhedron order: totalistic reversible class fails isotropy; next: hex/square weighted (D3Q15-like).
- Weighted (hex/square) reversible rules (weighted.py): 1500 random, best bulk anisotropy ~0.2 at t 34, none declining. Point source = lattice-scale wavelengths; next: long-wavelength packets, anisotropy vs wavelength.
- Closed runs (closed.py): reversible totalistic rules scramble any whole-stage start to uniform ~0.5 activity; local cycle periods 2/4 independent of surroundings. Need a count-conserving reversible rule for persistent context.
- Very coarse wave (coarse_wave.py): Kelvin 14-stencil, hex:square 2:1 weights -> anisotropy N^-4 (1e-3 at N 4); dispersion (pi/N)^2/6 regardless (1 % at N 9). Coarse light needs ~10 cells/wavelength.
- Slab bending (slice.py, preliminary, later step): imposed c(x); drift/ray 0.94-1.09 for lambda 4-16 (beam 24), achromatic only in a window cell << lambda << beam << gradient.
- Evolutionary search (evolve.py): 4800 reversible own+hex+square rules, 0 movers; quiet rules keep in-place blobs, active ones scramble.
- Plaquette flips (plaquette.py): reversible pairing vacuum, no wave: field decorrelates in ~4 sweeps, white spectrum. Missing: per-plaquette phase (conjugate variable), as in the quantum dimer photon.
- Phase count on plaquettes (phase.py): more memory, still no omega(k) peak in 6 variants; coupling needs oriented curl structure (lattice gauge leapfrog).
- Leapfrog / Bloch (bloch.py): Kelvin 24-plaquette curl has exactly 2 gapless isotropic modes, omega/k = sqrt(3/2) all directions to 1e-3 (photon, 2 polarizations) + 4 gapped flat modes at sqrt(24); integer dt=1 unstable; reversible counts possible via rounded shears dt=1/q.
- Single-period integer photon (single_period.py): lossless travel 200 periods, speed -> sqrt(3/2); no bit-exact per-period return (omega dt incommensurate); K needs small-valued fields.
